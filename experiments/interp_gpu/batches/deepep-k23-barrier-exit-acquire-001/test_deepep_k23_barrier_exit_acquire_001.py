"""CPU-only self-test for protocol-1 GPU batch `deepep-k23-barrier-exit-acquire-001` (Issue #2164)."""
import ast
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
for _p in (str(ROOT), str(SCRIPTS), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from experiments.interp_gpu.smoke.platform_fixture import platform_record  # noqa: E402
from gpurun import platform_facts  # noqa: E402
from gpurun import run as gpurun_run  # noqa: E402
from interp import tensorfile  # noqa: E402
import harness  # noqa: E402
import judge  # noqa: E402
import kernels  # noqa: E402

REQ_COMMIT = "c" * 40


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
    stale_init_by_test=None,
    stale_prev_by_test=None,
    other_mismatch_by_test=None,
    self_mismatch_by_test=None,
    aux_mismatch_by_test=None,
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

    stale_init_by_test = stale_init_by_test or {}
    stale_prev_by_test = stale_prev_by_test or {}
    other_mismatch_by_test = other_mismatch_by_test or {}
    self_mismatch_by_test = self_mismatch_by_test or {}
    aux_mismatch_by_test = aux_mismatch_by_test or {}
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
        "driver": "565.57.01",
        "gpus": [
            {"name": "NVIDIA H800 PCIe", "sm": 90},
            {"name": "NVIDIA H800 PCIe", "sm": 90},
        ],
        "versions": {
            "torch": "2.9.1+cu126",
            "triton": "3.5.1",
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
        num_local_experts = launch["num_local_experts"]
        slots_per_trial = 1 + num_local_experts
        exp_trials = n_rounds * n_trials
        exp_cells = exp_trials * slots_per_trial

        runs = []
        distinct = {}
        for rep_idx in range(test["repeats"]):
            outputs_map = {}
            for rank in range(test["ranks"]):
                peer = 1 - rank
                topo = list(topology_override_by_test.get(tid, [rank, 2, 2, 1, rank, rank]))
                cfg = list(
                    config_override_by_test.get(
                        tid, judge._expected_config(rank, 2, launch)
                    )
                )

                stale_init = 0
                stale_prev = 0
                other_mis = 0
                self_mis = 0
                aux_mis = 0
                if rep_idx == 0 and rank == 1:
                    stale_init = stale_init_by_test.get(tid, 0)
                    stale_prev = stale_prev_by_test.get(tid, 0)
                    other_mis = other_mismatch_by_test.get(tid, 0)
                    self_mis = self_mismatch_by_test.get(tid, 0)
                    aux_mis = aux_mismatch_by_test.get(tid, 0)

                stale_prior = stale_init + stale_prev
                stale_cells = stale_prior + other_mis
                stale_trials = 1 if stale_cells > 0 else 0
                stats = [
                    exp_trials,
                    exp_cells,
                    stale_trials,
                    stale_cells,
                    stale_prior,
                    stale_init,
                    stale_prev,
                    other_mis,
                    self_mis,
                    aux_mis,
                ]

                if stale_cells == 0:
                    witness = [-1, -1, -1, -1, -1, -1, -1, -1]
                elif stale_init > 0:
                    w_round = 0
                    w_trial = 0
                    w_buf = 0  # per_rank_buffer
                    w_slot = 0
                    w_exp = harness.write_tag_value(w_round, peer, w_trial, 0, slots_per_trial)
                    w_init = harness.init_tag_value(w_round, peer, 0)
                    witness = [w_round, w_trial, w_buf, w_slot, w_exp, w_init, -1, w_init]
                elif stale_prev > 0:
                    w_round = 1
                    w_trial = 5
                    w_buf = 1  # per_expert_buffer
                    w_slot = 3
                    slot_off = 1 + w_slot
                    w_exp = harness.write_tag_value(w_round, peer, w_trial, slot_off, slots_per_trial)
                    w_prev = harness.write_tag_value(w_round, peer, w_trial - 1, slot_off, slots_per_trial)
                    witness = [w_round, w_trial, w_buf, w_slot, w_exp, w_prev, w_trial - 1, w_prev]
                else:
                    w_round = 0
                    w_trial = 2
                    w_buf = 0
                    w_slot = 0
                    w_exp = harness.write_tag_value(w_round, peer, w_trial, 0, slots_per_trial)
                    w_prev = harness.write_tag_value(w_round, peer, w_trial - 1, 0, slots_per_trial)
                    witness = [w_round, w_trial, w_buf, w_slot, w_exp, -999, -2, w_prev]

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
                "wall_time_s": 14.5,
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
            "wall_time_s": 72.5,
        }
        if tid != drop_platform_for:
            meta["platform"] = plat
        _write_json(test_dir / "meta.json", meta)

    manifest = {
        "batch_id": judge.BATCH_ID,
        "protocol": 1,
        "mode": "dist",
        "request_commit": request_commit,
        "started": "2026-12-18T12:00:00Z",
        "finished": "2026-12-18T12:04:00Z",
        "env_mismatch": [],
        "limits_exceeded": False,
        "tests": manifest_tests,
    }
    _write_json(bundle_dir / "manifest.json", manifest)
    if write_done:
        (bundle_dir / "DONE").write_text("")
    return batch


def _get_inner_prim_func(tree, outer_name):
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == outer_name:
            for stmt in node.body:
                if isinstance(stmt, ast.FunctionDef):
                    return stmt
    raise AssertionError(f"inner prim_func not found inside {outer_name}")


def _call_name(stmt):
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


def _block0_and_other_branches(prim_fn):
    for node in ast.walk(prim_fn):
        if isinstance(node, ast.If) and isinstance(node.test, ast.Compare):
            if isinstance(node.test.left, ast.Name) and node.test.left.id == "bx":
                return node.body, node.orelse
    raise AssertionError(f"if bx == 0 branch not found in {prim_fn.name}")


def _block0_trial_loop_body(prim_fn):
    b0_body, _ = _block0_and_other_branches(prim_fn)
    for stmt in b0_body:
        if isinstance(stmt, ast.For) and isinstance(stmt.target, ast.Name) and stmt.target.id == "trial":
            return stmt.body
    raise AssertionError(f"block 0 trial loop not found in {prim_fn.name}")


class _FakeTensor:
    """Minimal NumPy-free 1D/2D tensor supporting harness.py CPU mocked execution."""

    def __init__(self, data, shape, dtype="int32", device="cuda:0"):
        self.data = list(data)
        self.shape = tuple(shape)
        self.dtype = dtype
        self.device = device

    @classmethod
    def from_nested(cls, vals, dtype="int32", device="cuda:0"):
        if vals and isinstance(vals[0], list):
            rows = len(vals)
            cols = len(vals[0])
            flat = [x for row in vals for x in row]
            return cls(flat, (rows, cols), dtype, device)
        return cls(list(vals), (len(vals),), dtype, device)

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

    def to(self, dtype):
        return _FakeTensor(self.data, self.shape, dtype, self.device)

    def unsqueeze(self, dim):
        assert len(self.shape) == 1
        if dim == 0:
            return _FakeTensor(self.data, (1, self.shape[0]), self.dtype, self.device)
        if dim == 1:
            return _FakeTensor(self.data, (self.shape[0], 1), self.dtype, self.device)
        raise NotImplementedError(dim)

    def expand(self, rows, cols):
        if self.shape == (1, cols):
            return _FakeTensor(self.data * rows, (rows, cols), self.dtype, self.device)
        if self.shape == (rows, 1):
            out = []
            for v in self.data:
                out.extend([v] * cols)
            return _FakeTensor(out, (rows, cols), self.dtype, self.device)
        raise NotImplementedError((self.shape, rows, cols))

    def _binary(self, other, op, out_dtype=None):
        dt = out_dtype or self.dtype
        if isinstance(other, _FakeTensor):
            assert self.shape == other.shape, f"shape mismatch {self.shape} vs {other.shape}"
            return _FakeTensor([op(a, b) for a, b in zip(self.data, other.data)], self.shape, dt, self.device)
        return _FakeTensor([op(a, other) for a in self.data], self.shape, dt, self.device)

    def __add__(self, other):
        return self._binary(other, lambda a, b: a + b)

    def __sub__(self, other):
        return self._binary(other, lambda a, b: a - b)

    def __mul__(self, other):
        return self._binary(other, lambda a, b: a * b)

    def __mod__(self, other):
        return self._binary(other, lambda a, b: a % b)

    def __floordiv__(self, other):
        return self._binary(other, lambda a, b: a // b)

    def __eq__(self, other):
        return self._binary(other, lambda a, b: a == b, "bool")

    def __ne__(self, other):
        return self._binary(other, lambda a, b: a != b, "bool")

    def __ge__(self, other):
        return self._binary(other, lambda a, b: a >= b, "bool")

    def __lt__(self, other):
        return self._binary(other, lambda a, b: a < b, "bool")

    def __invert__(self):
        return _FakeTensor([not a for a in self.data], self.shape, "bool", self.device)

    def __and__(self, other):
        return self._binary(other, lambda a, b: bool(a) and bool(b), "bool")

    def __or__(self, other):
        return self._binary(other, lambda a, b: bool(a) or bool(b), "bool")

    def __getitem__(self, key):
        if isinstance(key, int):
            if len(self.shape) == 1:
                return _FakeTensor([self.data[key]], (), self.dtype, self.device)
            rows, cols = self.shape
            return _FakeTensor(self.data[key * cols : (key + 1) * cols], (cols,), self.dtype, self.device)
        if isinstance(key, tuple) and len(key) == 2:
            r, c = key
            rows, cols = self.shape
            if isinstance(r, slice) and r == slice(None) and isinstance(c, int):
                return _FakeTensor([self.data[row * cols + c] for row in range(rows)], (rows,), self.dtype, self.device)
            if isinstance(r, slice) and r == slice(None) and isinstance(c, slice):
                start, stop, step = c.indices(cols)
                sel = list(range(start, stop, step))
                out = []
                for row in range(rows):
                    base = row * cols
                    for col in sel:
                        out.append(self.data[base + col])
                return _FakeTensor(out, (rows, len(sel)), self.dtype, self.device)
            if isinstance(r, int) and isinstance(c, int):
                return _FakeTensor([self.data[r * cols + c]], (), self.dtype, self.device)
        raise NotImplementedError(f"unsupported index {key!r}")

    def sum(self):
        return _FakeTensor([sum(1 if x is True else (0 if x is False else x) for x in self.data)], (), "int64", self.device)

    def any(self, dim=1):
        assert dim == 1 and len(self.shape) == 2
        rows, cols = self.shape
        out = [any(self.data[r * cols : (r + 1) * cols]) for r in range(rows)]
        return _FakeTensor(out, (rows,), "bool", self.device)

    def nonzero(self, as_tuple=False):
        assert not as_tuple and len(self.shape) == 1
        idxs = [i for i, v in enumerate(self.data) if v]
        return _FakeTensor(idxs, (len(idxs), 1), "int64", self.device)

    def item(self):
        assert len(self.data) == 1
        return self.data[0]


class BatchManifestAndWordingTests(unittest.TestCase):
    def test_batch_json_matches_builder_and_passes_gpurun(self):
        loaded = gpurun_run.load_batch(HERE)
        built = judge.build_batch_spec()
        self.assertEqual(loaded, built)
        self.assertEqual(loaded["batch_id"], "deepep-k23-barrier-exit-acquire-001")
        self.assertEqual(loaded["protocol"], 1)
        self.assertEqual(loaded["mode"], "dist")
        self.assertEqual(
            loaded["requires"],
            {"sm": 90, "gpus": 2, "nodes": 1, "env": "tilescale-deepep"},
        )
        self.assertEqual(len(loaded["tests"]), 3)
        for test in loaded["tests"]:
            self.assertEqual(test["frontend"], "tilescale")
            self.assertEqual(test["launcher"], "tilescale-deepep")
            self.assertEqual(test["ranks"], 2)
            self.assertEqual(test["repeats"], 5)
            self.assertEqual(test["launch"]["num_ctas"], 3)
            self.assertEqual(test["launch"]["threads"], 128)
            self.assertEqual(test["launch"]["n_trials"], 50000)
            self.assertEqual(test["launch"]["n_rounds"], 4)
            self.assertEqual(test["launch"]["tilescale_commit"], harness.TILESCALE_COMMIT)
            self.assertEqual(test["launch"]["sync_h_sha256"], harness.SYNC_H_SHA256)
            # Confirm total directed trials >> LIT-b11 (49,152)
            total_directed = test["repeats"] * test["ranks"] * test["launch"]["n_rounds"] * test["launch"]["n_trials"]
            self.assertEqual(total_directed, 2_000_000)
            self.assertGreater(total_directed, 49_152 * 20)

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

    def test_wording_boundaries_and_sanitization_across_all_batch_files(self):
        readme = (HERE / "README.md").read_text()
        notes = "\n".join(judge.build_batch_spec()["notes"])
        for text in (readme, notes):
            self.assertIn(harness.TILESCALE_COMMIT, text)
            self.assertIn(harness.SYNC_H_SHA256, text)
            self.assertIn("observed_consistent", text)
            self.assertIn("observed_inconsistent", text)
            self.assertIn("unavailable", text)
            self.assertIn("undocumented reliance", text)
            self.assertIn("甲", text)

        # Never call any outcome a bug or defect, and never leak local paths/IPs/emails.
        for fname in ("README.md", "batch.json", "harness.py", "kernels.py", "judge.py", "modules.json"):
            content = (HERE / fname).read_text()
            self.assertNotRegex(content.lower(), r"\b(bug|bugs|defect|defects)\b", f"forbidden word in {fname}")
            self.assertNotRegex(content, r"/home/|/Users/|/dev/shm/", f"local path leak in {fname}")
            self.assertNotRegex(content, r"\b\d{1,3}(?:\.\d{1,3}){3}\b", f"IP leak in {fname}")
            self.assertNotRegex(content, r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", f"email leak in {fname}")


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
        self.assertEqual(len(pins["modules"]), 10)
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
                if name in (
                    "tilelang",
                    "tilelang.jit",
                    "tilelang.distributed",
                    "tilelang.language",
                    "tilelang.language.distributed",
                ):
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
            for rel in harness.load_module_pins(HERE)["checkout_files"]:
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
                    mock.patch.object(
                        harness,
                        "DISPATCH_PY_SHA256",
                        checkout_files["examples/distributed/deepseek_deepep/intranode/dispatch.py"],
                    ), \
                    mock.patch.object(harness.importlib, "import_module", side_effect=fake_modules.__getitem__):
                tl_mod, lang_mod, dist_mod = harness.load_pinned_runtime(batch_dir)
                self.assertIs(tl_mod, fake_modules["tilelang"])
                self.assertIs(lang_mod, fake_modules["tilelang.language"])
                self.assertIs(dist_mod, fake_modules["tilelang.distributed.utils"])

                # Live RED tamper check: sync.h mutation must fail closed.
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

    def test_non_block0_never_touches_count_buffers_or_barriers(self):
        forbidden_names = {
            "per_rank_buffer",
            "per_expert_buffer",
            "start_barrier",
            "handoff_barrier",
            "end_barrier",
            "captured_rank",
            "captured_expert",
        }
        for builder_name in (
            "build_k23_plain_exit",
            "build_k23_acquire_exit_control",
            "build_k23_sync_blocks_control",
        ):
            prim_fn = _get_inner_prim_func(self.tree, builder_name)
            _, other_body = _block0_and_other_branches(prim_fn)
            referenced = {
                n.id
                for stmt in other_body
                for n in ast.walk(stmt)
                if isinstance(n, ast.Name)
            }
            self.assertTrue(
                referenced.isdisjoint(forbidden_names),
                f"{builder_name} bx >= 1 touched forbidden symbols: {referenced & forbidden_names}",
            )
            self.assertIn("channel_prefix_matrix", referenced)
            self.assertIn("is_token_in_rank", referenced)

    def test_acquire_control_ast_diff_is_exactly_post_dd70_fence_sys(self):
        plain_fn = _get_inner_prim_func(self.tree, "build_k23_plain_exit")
        ctrl_fn = _get_inner_prim_func(self.tree, "build_k23_acquire_exit_control")

        plain_body = _block0_trial_loop_body(plain_fn)
        ctrl_body = _block0_trial_loop_body(ctrl_fn)

        p_idx = [
            i for i, s in enumerate(plain_body)
            if _call_name(s) == "T.barrier_blocks" and _call_arg0_name(s) == "handoff_barrier"
        ]
        c_idx = [
            i for i, s in enumerate(ctrl_body)
            if _call_name(s) == "T.barrier_blocks" and _call_arg0_name(s) == "handoff_barrier"
        ]
        self.assertEqual(len(p_idx), 1)
        self.assertEqual(len(c_idx), 1)
        p_bar, c_bar = p_idx[0], c_idx[0]
        self.assertEqual(p_bar, c_bar)

        # Plain-exit goes straight from DD:70 T.barrier_blocks(handoff_barrier) to plain loads (`if tx == rank`).
        self.assertIsInstance(plain_body[p_bar + 1], ast.If)
        self.assertNotIn("T.fence_sys", ast.dump(plain_body[p_bar + 1]))

        # Control inserts exactly [T.fence_sys(), T.sync_threads()] immediately after DD:70.
        self.assertEqual(_call_name(ctrl_body[c_bar + 1]), "T.fence_sys")
        self.assertEqual(_call_name(ctrl_body[c_bar + 2]), "T.sync_threads")

        stripped_ctrl = ctrl_body[: c_bar + 1] + ctrl_body[c_bar + 3 :]
        self.assertEqual([ast.dump(s) for s in plain_body], [ast.dump(s) for s in stripped_ctrl])

        # Non-block-0 branches are strictly identical.
        _, plain_other = _block0_and_other_branches(plain_fn)
        _, ctrl_other = _block0_and_other_branches(ctrl_fn)
        self.assertEqual([ast.dump(s) for s in plain_other], [ast.dump(s) for s in ctrl_other])

    def test_sync_blocks_control_differs_only_by_dd70_handoff_barrier_call(self):
        plain_fn = _get_inner_prim_func(self.tree, "build_k23_plain_exit")
        sync_fn = _get_inner_prim_func(self.tree, "build_k23_sync_blocks_control")

        plain_body = _block0_trial_loop_body(plain_fn)
        sync_body = _block0_trial_loop_body(sync_fn)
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

    def test_verify_generated_cuda_and_pair_diff_with_red_mutations(self):
        plain_cuda = """
        #include <tl_templates/cuda/sync.h>
        extern "C" __global__ void k23_plain_exit_kernel() {
          tl::barrier_blocks<false>(off0, r, 2);
          tl::st<Semantic::WEAK, Scope::GPU, false>(p_rank, v0);
          tl::st<Semantic::WEAK, Scope::GPU, false>(p_exp, v1);
          tl::barrier_blocks(off1, r, 2);
          captured_rank[i] = per_rank_buffer[i];
          __syncthreads();
          tl::barrier_blocks(off2, r, 2);
          tl::memory_fence_sys();
          __syncthreads();
        }
        """
        ctrl_cuda = """
        #include <tl_templates/cuda/sync.h>
        extern "C" __global__ void k23_acquire_exit_control_kernel() {
          tl::barrier_blocks<false>(off0, r, 2);
          tl::st<Semantic::WEAK, Scope::GPU, false>(p_rank, v0);
          tl::st<Semantic::WEAK, Scope::GPU, false>(p_exp, v1);
          tl::barrier_blocks(off1, r, 2);
          tl::memory_fence_sys();
          __syncthreads();
          captured_rank[i] = per_rank_buffer[i];
          __syncthreads();
          tl::barrier_blocks(off2, r, 2);
          tl::memory_fence_sys();
          __syncthreads();
        }
        """
        sync_cuda = """
        #include <tl_templates/cuda/sync.h>
        extern "C" __global__ void k23_sync_blocks_control_kernel() {
          tl::barrier_blocks<false>(off0, r, 2);
          tl::st<Semantic::WEAK, Scope::GPU, false>(p_rank, v0);
          tl::st<Semantic::WEAK, Scope::GPU, false>(p_exp, v1);
          tl::barrier_blocks<false>(off1, r, 2);
          captured_rank[i] = per_rank_buffer[i];
          __syncthreads();
          tl::barrier_blocks(off2, r, 2);
          tl::memory_fence_sys();
          __syncthreads();
        }
        """

        kernels.verify_generated_cuda("k23_plain_exit", plain_cuda)
        kernels.verify_generated_cuda("k23_acquire_exit_control", ctrl_cuda)
        kernels.verify_generated_cuda("k23_sync_blocks_control", sync_cuda)
        kernels.verify_generated_cuda_pair_diff(plain_cuda, ctrl_cuda)

        # Live RED mutations: cross-variant mismatches must raise.
        with self.assertRaises(ValueError):
            kernels.verify_generated_cuda("k23_plain_exit", ctrl_cuda)
        with self.assertRaises(ValueError):
            kernels.verify_generated_cuda("k23_plain_exit", sync_cuda)
        with self.assertRaises(ValueError):
            kernels.verify_generated_cuda("k23_acquire_exit_control", plain_cuda)
        with self.assertRaises(ValueError):
            kernels.verify_generated_cuda("k23_sync_blocks_control", plain_cuda)

        # Live RED mutation: removing __syncthreads() after DD:70 exit fence must fail pair diff.
        ctrl_missing_sync = ctrl_cuda.replace("tl::memory_fence_sys();\n          __syncthreads();\n          captured_rank", "tl::memory_fence_sys();\n          captured_rank")
        with self.assertRaisesRegex(ValueError, "__syncthreads"):
            kernels.verify_generated_cuda_pair_diff(plain_cuda, ctrl_missing_sync)

        # Live RED mutation: extra unrelated difference between plain and control must fail pair diff.
        ctrl_extra_diff = ctrl_cuda.replace("captured_rank[i] = per_rank_buffer[i];", "captured_rank[i] = per_rank_buffer[i] + 1;")
        with self.assertRaisesRegex(ValueError, "outside the DD:70 exit"):
            kernels.verify_generated_cuda_pair_diff(plain_cuda, ctrl_extra_diff)


class MockedHarnessRunTests(unittest.TestCase):
    def _small_launch(self, variant):
        spec = harness.VARIANT_SPECS[variant]
        return {
            "variant": variant,
            "tilescale_commit": harness.TILESCALE_COMMIT,
            "sync_h_sha256": harness.SYNC_H_SHA256,
            "num_ctas": spec["num_ctas"],
            "threads": 128,
            "num_local_experts": 4,
            "num_channels": 4,
            "tokens_per_channel": 4,
            "n_trials": 6,
            "n_rounds": 2,
            "use_barrier_blocks": spec["use_barrier_blocks"],
            "exit_acquire_fence": spec["exit_acquire_fence"],
        }

    def test_validate_launch_accepts_all_variants_and_rejects_mismatch(self):
        env = {"WORLD_SIZE": "2", "LOCAL_WORLD_SIZE": "2", "LOCAL_RANK": "0"}
        with mock.patch.dict(os.environ, env, clear=False):
            for test in judge.build_batch_spec()["tests"]:
                cfg = harness.validate_launch(0, 2, test["launch"])
                self.assertEqual(cfg["variant"], test["launch"]["variant"])

            # Live RED mutation: mismatched exit_acquire_fence
            bad = dict(judge.build_batch_spec()["tests"][0]["launch"], exit_acquire_fence=True)
            with self.assertRaisesRegex(ValueError, "disagree with VARIANT_SPECS"):
                harness.validate_launch(0, 2, bad)

            # Live RED mutation: adding helper CTAs violates K23 geometry
            bad_ctas = dict(judge.build_batch_spec()["tests"][0]["launch"], num_ctas=264)
            with self.assertRaisesRegex(ValueError, "disagree with VARIANT_SPECS"):
                harness.validate_launch(0, 2, bad_ctas)

            # Live RED mutation: wrong sync.h digest
            bad_pin = dict(judge.build_batch_spec()["tests"][0]["launch"], sync_h_sha256="0" * 64)
            with self.assertRaisesRegex(ValueError, "sync_h_sha256"):
                harness.validate_launch(0, 2, bad_pin)

    def _run_mocked(
        self,
        variant,
        *,
        inject_stale_rank_init=None,
        inject_stale_expert_prev=None,
        inject_other_rank=None,
        inject_self_corrupt=False,
        inject_meta_corrupt=False,
        inject_prefix_corrupt=False,
    ):
        launch = self._small_launch(variant)
        n_trials = launch["n_trials"]
        n_exp = launch["num_local_experts"]
        n_ch = launch["num_channels"]
        tok_per_ch = launch["tokens_per_channel"]
        slots_per_trial = 1 + n_exp

        fake_torch = types.ModuleType("torch")
        fake_torch.int32 = "int32"
        fake_torch.int64 = "int64"
        fake_torch.tensor = lambda vals, dtype="int32", device="cuda:0": _FakeTensor.from_nested(vals, dtype, device)
        fake_torch.empty = lambda shape, dtype="int32", device="cuda:0": _FakeTensor(
            [0] * (shape[0] * shape[1] if len(shape) == 2 else shape[0]), shape, dtype, device
        )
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
            "k23_plain_exit": (
                "tl::barrier_blocks<false>(a); tl::st<W>(p,v); tl::barrier_blocks(b); "
                "__syncthreads(); tl::barrier_blocks(c); tl::memory_fence_sys(); __syncthreads();"
            ),
            "k23_acquire_exit_control": (
                "tl::barrier_blocks<false>(a); tl::st<W>(p,v); tl::barrier_blocks(b); "
                "tl::memory_fence_sys(); __syncthreads(); tl::barrier_blocks(c); tl::memory_fence_sys(); __syncthreads();"
            ),
            "k23_sync_blocks_control": (
                "tl::barrier_blocks<false>(a); tl::st<W>(p,v); tl::barrier_blocks<false>(b); "
                "__syncthreads(); tl::barrier_blocks(c); tl::memory_fence_sys(); __syncthreads();"
            ),
        }

        round_counter = [0]

        class _FakeKernel:
            def __init__(self):
                self.inited_with = None

            def get_kernel_source(self):
                return cuda_by_variant[variant]

            def initialize(self, allocator=None):
                self.inited_with = allocator

            def __call__(
                self,
                rank,
                tag_self,
                per_rank_buffer,
                per_expert_buffer,
                start_b,
                handoff_b,
                end_b,
                captured_rank,
                captured_expert,
                rank_prefix_sink,
                expert_sum_sink,
                channel_meta,
                is_token_in_rank,
                channel_prefix_matrix,
            ):
                r_idx = round_counter[0]
                round_counter[0] += 1
                peer = 1 - rank
                tag_peer = harness.write_tag_base(r_idx, peer)
                init_peer = harness.init_tag_value(r_idx, peer, 0)

                rank_rows = []
                exp_rows = []
                for t in range(n_trials):
                    v_self = tag_self + t * slots_per_trial
                    v_peer = tag_peer + t * slots_per_trial
                    row_r = [0, 0]
                    row_r[rank] = v_self
                    row_r[peer] = v_peer
                    if r_idx == 0 and inject_stale_rank_init == t:
                        row_r[peer] = init_peer
                    if r_idx == 0 and inject_other_rank == t:
                        row_r[peer] = -777
                    if r_idx == 0 and inject_self_corrupt and t == 1:
                        row_r[rank] = -555
                    rank_rows.extend(row_r)

                    row_e = [0] * (2 * n_exp)
                    for e in range(n_exp):
                        row_e[rank * n_exp + e] = tag_self + t * slots_per_trial + 1 + e
                        val_pe = tag_peer + t * slots_per_trial + 1 + e
                        if r_idx == 0 and inject_stale_expert_prev == (t, e):
                            # Stale value from trial t - 1
                            val_pe = tag_peer + (t - 1) * slots_per_trial + 1 + e
                        row_e[peer * n_exp + e] = val_pe
                    exp_rows.extend(row_e)

                captured_rank.data = rank_rows
                captured_expert.data = exp_rows

                channel_meta.zero_()
                if r_idx == 0 and inject_meta_corrupt:
                    channel_meta.data[0] = 1

                _, exp_pref = harness.build_token_routing_pattern(r_idx, n_ch, tok_per_ch)
                flat_pref = [x for row in exp_pref for x in row]
                if r_idx == 0 and inject_prefix_corrupt:
                    flat_pref[0] += 9
                channel_prefix_matrix.data = flat_pref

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
            "stats": _FakeTensor([0] * 10, (10,), "int64", "cuda:1"),
            "first_witness": _FakeTensor([0] * 8, (8,), "int64", "cuda:1"),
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

    def test_mocked_run_clean_stale_init_stale_prev_and_errors(self):
        # Clean run
        clean = self._run_mocked("k23_plain_exit")
        self.assertEqual(clean["topology"].data, [1, 2, 2, 1, 1, 1])
        self.assertEqual(clean["stats"].data, [12, 60, 0, 0, 0, 0, 0, 0, 0, 0])
        self.assertEqual(clean["first_witness"].data, [-1, -1, -1, -1, -1, -1, -1, -1])

        # Stale initial sentinel on per_rank_buffer (trial 0)
        stale_init = self._run_mocked("k23_plain_exit", inject_stale_rank_init=0)
        self.assertEqual(stale_init["stats"].data, [12, 60, 1, 1, 1, 1, 0, 0, 0, 0])
        exp0 = harness.write_tag_value(0, 0, 0, 0, 5)
        init0 = harness.init_tag_value(0, 0, 0)
        self.assertEqual(stale_init["first_witness"].data, [0, 0, 0, 0, exp0, init0, -1, init0])

        # Stale previous-trial read on per_expert_buffer (trial 3, expert 2 -> observed trial 2)
        stale_prev = self._run_mocked("k23_plain_exit", inject_stale_expert_prev=(3, 2))
        self.assertEqual(stale_prev["stats"].data, [12, 60, 1, 1, 1, 0, 1, 0, 0, 0])
        exp_e = harness.write_tag_value(0, 0, 3, 3, 5)
        prev_e = harness.write_tag_value(0, 0, 2, 3, 5)
        self.assertEqual(stale_prev["first_witness"].data, [0, 3, 1, 2, exp_e, prev_e, 2, prev_e])

        # Other mismatch + self mismatch + aux (meta + prefix) mismatches
        errs = self._run_mocked(
            "k23_acquire_exit_control",
            inject_other_rank=2,
            inject_self_corrupt=True,
            inject_meta_corrupt=True,
            inject_prefix_corrupt=True,
        )
        self.assertEqual(errs["stats"].data, [12, 60, 1, 1, 0, 0, 0, 1, 1, 2])
        self.assertEqual(errs["first_witness"].data[6], -2)

    def test_compile_failure_raises_k23_compile_error(self):
        fake_tl = types.SimpleNamespace(compile=mock.Mock(side_effect=RuntimeError("boom")))
        fake_kernels = types.SimpleNamespace(
            KERNEL_BUILDERS={"k23_plain_exit": lambda *a: "pf"},
            verify_generated_cuda=lambda *a: None,
        )
        cfg = {
            "variant": "k23_plain_exit",
            "n_trials": 4,
            "num_local_experts": 4,
            "num_channels": 4,
            "tokens_per_channel": 4,
            "threads": 128,
            "num_ctas": 3,
        }
        with self.assertRaises(harness.K23CompileError):
            harness._compile_variant(fake_tl, object(), fake_kernels, cfg)


class OfflineJudgeAndPlatformTests(unittest.TestCase):
    def test_zero_stale_observed_consistent_reports_exact_upper_bounds_and_exits_0(self):
        with tempfile.TemporaryDirectory() as tmp:
            bdir = Path(tmp) / "bundle"
            batch = _build_synthetic_bundle(
                bdir,
                stale_prev_by_test={"k23_dd70/sync_blocks_control": 19},
            )
            # gpurun check-platform must pass on valid bundle.
            classifications = platform_facts.require_platform(batch, bdir)
            self.assertEqual(set(classifications.values()), {"ok"})

            report = judge.judge_bundle(HERE, bdir, request_commit=REQ_COMMIT)
            self.assertEqual(report["batch_verdict"], "observed_consistent")
            self.assertTrue(report["ok"])
            self.assertFalse(report["candidate_reproduced"])
            self.assertIn("undocumented reliance", report["classification_boundary"])
            self.assertTrue(report["sensitivity"]["sensitivity_demonstrated"])
            self.assertEqual(report["sensitivity"]["negative_control_verdict"], "observed_inconsistent")

            pair = report["pairs"]["k23_dd70"]
            self.assertEqual(pair["verdict"], "observed_consistent")
            bounds = pair["statistical_bounds"]
            self.assertEqual(bounds["directed_trials"], 2_000_000)
            self.assertEqual(bounds["bidirectional_steps"], 1_000_000)
            self.assertEqual(bounds["stale_trials"], 0)
            self.assertAlmostEqual(bounds["rule_of_three_95_upper_bound_per_directed_trial"], 1.5e-6, places=12)
            self.assertAlmostEqual(bounds["rule_of_three_95_upper_bound_per_k23_step"], 3.0e-6, places=12)
            self.assertAlmostEqual(
                bounds["exact_binomial_95_upper_bound_per_directed_trial"],
                1.0 - (0.05 ** (1.0 / 2_000_000)),
                places=12,
            )

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = judge.main([str(bdir), "--request-commit", REQ_COMMIT, "--json"])
            self.assertEqual(rc, 0)
            parsed = json.loads(buf.getvalue())
            self.assertEqual(parsed["batch_verdict"], "observed_consistent")

            md = judge.render_markdown(report)
            self.assertIn("observed_consistent", md)
            self.assertIn("1.500e-06", md)
            self.assertIn("k23_dd70/sync_blocks_control", md)

    def test_candidate_stale_init_and_prev_trial_report_observed_inconsistent_and_exit_1(self):
        for case_name, kwargs in (
            ("stale_init_per_rank", {"stale_init_by_test": {"k23_dd70/plain_exit": 1}}),
            ("stale_prev_per_expert", {"stale_prev_by_test": {"k23_dd70/plain_exit": 4}}),
        ):
            with self.subTest(case=case_name), tempfile.TemporaryDirectory() as tmp:
                bdir = Path(tmp) / "bundle"
                _build_synthetic_bundle(
                    bdir,
                    stale_prev_by_test={
                        **kwargs.get("stale_prev_by_test", {}),
                        "k23_dd70/sync_blocks_control": 33,
                    },
                    stale_init_by_test=kwargs.get("stale_init_by_test", {}),
                )
                report = judge.judge_bundle(HERE, bdir, request_commit=REQ_COMMIT)
                self.assertEqual(report["batch_verdict"], "observed_inconsistent")
                self.assertFalse(report["ok"])
                self.assertTrue(report["candidate_reproduced"])
                self.assertEqual(report["pairs"]["k23_dd70"]["verdict"], "observed_inconsistent")

                cand = next(e for e in report["tests"] if e["id"] == "k23_dd70/plain_exit")
                self.assertEqual(cand["verdict"], "observed_inconsistent")
                self.assertEqual(cand["detail"], "candidate_stale_observed")
                self.assertIsNone(cand["statistical_bounds"]["rule_of_three_95_upper_bound_per_directed_trial"])
                self.assertGreater(cand["statistical_bounds"]["observed_stale_trial_rate"], 0.0)
                self.assertEqual(len(cand["first_witnesses"]), 1)

                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = judge.main([str(bdir), "--request-commit", REQ_COMMIT])
                self.assertEqual(rc, 1)
                self.assertIn("Batch verdict: `observed_inconsistent`", buf.getvalue())

    def test_strong_control_anomaly_marks_unavailable_and_invalidates_pair(self):
        with tempfile.TemporaryDirectory() as tmp:
            bdir = Path(tmp) / "bundle"
            _build_synthetic_bundle(
                bdir,
                stale_init_by_test={
                    "k23_dd70/plain_exit": 3,
                    "k23_dd70/acquire_exit_control": 1,
                },
            )
            report = judge.judge_bundle(HERE, bdir, request_commit=REQ_COMMIT)
            self.assertEqual(report["batch_verdict"], "unavailable")
            self.assertFalse(report["ok"])
            self.assertFalse(report["candidate_reproduced"])
            self.assertEqual(report["pairs"]["k23_dd70"]["verdict"], "unavailable")
            ctrl = next(e for e in report["tests"] if e["id"] == "k23_dd70/acquire_exit_control")
            self.assertEqual(ctrl["verdict"], "unavailable")
            self.assertEqual(ctrl["detail"], "control_anomaly")
            self.assertTrue(ctrl["control_anomaly"])

    def test_protocol_errors_and_a8_failures_report_unavailable(self):
        cases = (
            ("other_mismatch", {"other_mismatch_by_test": {"k23_dd70/plain_exit": 1}}, "protocol_error"),
            ("self_mismatch", {"self_mismatch_by_test": {"k23_dd70/plain_exit": 2}}, "protocol_error"),
            ("aux_mismatch", {"aux_mismatch_by_test": {"k23_dd70/plain_exit": 1}}, "protocol_error"),
            ("bad_config", {"config_override_by_test": {"k23_dd70/plain_exit": [0] * 11}}, "protocol_error"),
            ("bad_topology", {"topology_override_by_test": {"k23_dd70/plain_exit": [0, 1, 1, 1, 0, 0]}}, "protocol_error"),
            ("bad_witness", {"stale_init_by_test": {"k23_dd70/plain_exit": 1}, "witness_override_by_test": {"k23_dd70/plain_exit": [0, 0, 0, 0, 1, 2, -1, 2]}}, "protocol_error"),
            ("a8_false", {"a8_override_by_test": {"k23_dd70/plain_exit": {"0->1": False}}}, "a8_failure"),
            ("non_ok_status", {"status_by_test": {"k23_dd70/plain_exit": "runtime_error"}}, "non_ok_status"),
            ("skipped_env", {"status_by_test": {"k23_dd70/plain_exit": "skipped_env"}}, "skipped_env"),
        )
        for name, kwargs, expected_detail in cases:
            with self.subTest(case=name), tempfile.TemporaryDirectory() as tmp:
                bdir = Path(tmp) / "bundle"
                _build_synthetic_bundle(bdir, **kwargs)
                report = judge.judge_bundle(HERE, bdir, request_commit=REQ_COMMIT)
                entry = next(e for e in report["tests"] if e["id"] == "k23_dd70/plain_exit")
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
                judge.judge_bundle(HERE, bdir, request_commit="d" * 40)

        # Missing DL-03 platform record
        with tempfile.TemporaryDirectory() as tmp:
            bdir = Path(tmp) / "bundle"
            _build_synthetic_bundle(bdir, drop_platform_for="k23_dd70/plain_exit")
            with self.assertRaisesRegex(judge.BundleError, "platform"):
                judge.judge_bundle(HERE, bdir, request_commit=REQ_COMMIT)

        # Wrong tilelang pin in env.json
        with tempfile.TemporaryDirectory() as tmp:
            bdir = Path(tmp) / "bundle"
            _build_synthetic_bundle(
                bdir,
                env_overrides={
                    "versions": {
                        "torch": "2.9.1+cu126",
                        "tilelang": "0.1.7+cuda.git71e7145",
                    }
                },
            )
            with self.assertRaisesRegex(judge.BundleError, "batch.requires"):
                judge.judge_bundle(HERE, bdir, request_commit=REQ_COMMIT)


if __name__ == "__main__":
    unittest.main()
