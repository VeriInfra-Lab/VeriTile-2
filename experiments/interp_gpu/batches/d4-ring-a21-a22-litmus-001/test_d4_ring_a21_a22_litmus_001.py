#!/usr/bin/env python3
"""CPU-only self-tests for protocol-1 GPU batch `d4-ring-a21-a22-litmus-001` (Issue #1590).

Requires no GPU, torch, triton, or triton_dist installation.
"""
import contextlib
from hashlib import sha256
import inspect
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
from interp import tensorfile  # noqa: E402
import harness  # noqa: E402
import judge  # noqa: E402


class _FakeTensor:
    """Minimal pure-Python tensor supporting the PyTorch ops used by harness.py."""

    def __init__(self, data, dtype, device="cuda:0", shape=None):
        self.data = data
        self.dtype = dtype
        self.device = device
        if shape is not None:
            self.shape = tuple(shape)
        elif isinstance(data, list) and data and isinstance(data[0], list):
            self.shape = (len(data), len(data[0]))
        elif isinstance(data, list):
            self.shape = (len(data),)
        else:
            self.shape = ()

    def _flat(self):
        if len(self.shape) == 2:
            return [v for row in self.data for v in row]
        return list(self.data)

    def reshape(self, *dims):
        flat = self._flat()
        if len(dims) == 1 and dims[0] == -1:
            return _FakeTensor(flat, self.dtype, self.device, shape=(len(flat),))
        if len(dims) == 2:
            r, c = dims
            rows = [flat[i * c:(i + 1) * c] for i in range(r)]
            return _FakeTensor(rows, self.dtype, self.device, shape=(r, c))
        raise NotImplementedError(f"reshape {dims}")

    def copy_(self, other):
        if isinstance(other.data, list) and other.data and isinstance(other.data[0], list):
            self.data = [list(row) for row in other.data]
        elif isinstance(other.data, list):
            self.data = list(other.data)
        else:
            self.data = other.data
        self.shape = other.shape
        return self

    def zero_(self):
        return self.fill_(0)

    def fill_(self, val):
        if len(self.shape) == 2:
            r, c = self.shape
            self.data = [[val] * c for _ in range(r)]
        else:
            self.data = [val] * self.shape[0]
        return self

    def __add__(self, scalar):
        if len(self.shape) == 2:
            return _FakeTensor([[v + scalar for v in row] for row in self.data], self.dtype, self.device, self.shape)
        return _FakeTensor([v + scalar for v in self.data], self.dtype, self.device, self.shape)

    def __ne__(self, other):
        if len(self.shape) == 2:
            return _FakeTensor(
                [[a != b for a, b in zip(r1, r2)] for r1, r2 in zip(self.data, other.data)],
                "bool",
                self.device,
                self.shape,
            )
        return _FakeTensor([a != b for a, b in zip(self.data, other.data)], "bool", self.device, self.shape)

    def __eq__(self, other):
        if len(self.shape) == 2:
            return _FakeTensor(
                [[a == b for a, b in zip(r1, r2)] for r1, r2 in zip(self.data, other.data)],
                "bool",
                self.device,
                self.shape,
            )
        return _FakeTensor([a == b for a, b in zip(self.data, other.data)], "bool", self.device, self.shape)

    def __and__(self, other):
        if len(self.shape) == 2:
            return _FakeTensor(
                [[bool(a) and bool(b) for a, b in zip(r1, r2)] for r1, r2 in zip(self.data, other.data)],
                "bool",
                self.device,
                self.shape,
            )
        return _FakeTensor([bool(a) and bool(b) for a, b in zip(self.data, other.data)], "bool", self.device, self.shape)

    def any(self, dim=None):
        assert dim == 1 and len(self.shape) == 2
        return _FakeTensor([any(row) for row in self.data], "bool", self.device, shape=(self.shape[0],))

    def sum(self):
        return _FakeTensor(sum(int(v) for v in self._flat()), "int64", self.device, shape=())

    def nonzero(self, as_tuple=False):
        assert not as_tuple and len(self.shape) == 1
        idxs = [[i] for i, v in enumerate(self.data) if v]
        return _FakeTensor(idxs, "int64", self.device, shape=(len(idxs), 1))

    def __getitem__(self, key):
        if isinstance(key, tuple):
            return _FakeTensor(self.data[key[0]][key[1]], self.dtype, self.device, shape=())
        return self.data[key]

    def item(self):
        assert not isinstance(self.data, list)
        return self.data


def _make_fake_torch(device_idx=0):
    mod = types.ModuleType("torch")
    mod.int32 = "int32"
    mod.int64 = "int64"
    mod.uint64 = "uint64"
    mod.cuda = types.SimpleNamespace(
        current_device=lambda: device_idx,
        current_stream=lambda: "fake_stream",
        synchronize=lambda: None,
    )
    mod.arange = lambda n, dtype=None, device=None: _FakeTensor(list(range(n)), dtype, device, shape=(n,))
    mod.zeros = lambda shape, dtype=None, device=None: _FakeTensor(
        ([[0] * shape[1] for _ in range(shape[0])] if len(shape) == 2 else [0] * shape[0]),
        dtype,
        device,
        shape=shape,
    )
    mod.empty = lambda shape, dtype=None, device=None: _FakeTensor(
        ([[0] * shape[1] for _ in range(shape[0])] if len(shape) == 2 else [0] * shape[0]),
        dtype,
        device,
        shape=shape,
    )
    mod.tensor = lambda vals, dtype=None, device=None: _FakeTensor(list(vals), dtype, device, shape=(len(vals),))
    return mod


def _pack_int32(vals):
    return tensorfile.Tensor("int32", [len(vals)], struct.pack(f"<{len(vals)}i", *vals))


def _pack_int64(vals):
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
    request_commit="a" * 40,
    omit_done=False,
    drop_platform_for=(),
    stale_injections=None,
    warmup_injections=None,
    config_override=None,
    stats_override=None,
    status_override=None,
    drop_env_version=None,
):
    """Build a synthetic protocol-1 GPU result bundle matching `batch.json`."""
    bundle = Path(root)
    bundle.mkdir(parents=True, exist_ok=True)
    batch = json.loads((BATCH_DIR / "batch.json").read_text())
    stale_injections = stale_injections or {}
    warmup_injections = warmup_injections or {}
    status_override = status_override or {}

    versions = {
        "torch": "2.6.0+cu126",
        "triton": "3.7.1",
        "triton_dist": "0.1.0+git7908e4e",
        "nvshmem_library": "3.6.5",
        "nvshmem_bindings": "0.1.0",
    }
    if drop_env_version:
        versions.pop(drop_env_version, None)
    (bundle / "env.json").write_text(json.dumps({
        "python": "3.11.9",
        "cuda": "12.6",
        "driver": "570.86.15",
        "nodes": 1,
        "gpus": [{"name": "NVIDIA H800", "sm": 90}, {"name": "NVIDIA H800", "sm": 90}],
        "versions": versions,
    }))

    tests_status = {}
    for test in batch["tests"]:
        tid = test["id"]
        t_status = status_override.get(tid, "ok")
        tests_status[tid] = t_status
        tdir = bundle / tid
        tdir.mkdir(parents=True, exist_ok=True)

        launch = test["launch"]
        writer_ctas = int(launch["writer_ctas"])
        block_size = int(launch["block_size"])
        n_trials = int(launch["n_trials"])
        n_rounds = int(launch["n_rounds"])
        total_cells = writer_ctas * block_size
        trials_per_rank = (n_rounds // 2) * n_trials
        cells_per_rank = trials_per_rank * total_cells

        if t_status != "ok":
            meta = {"status": t_status, "ranks": test["ranks"], "launcher": test["launcher"]}
        else:
            runs = []
            distinct = {}
            for rep_idx in range(test["repeats"]):
                outs = {}
                for rank in range(test["ranks"]):
                    topo = [rank, 2, 2, 1, rank, rank]
                    cfg = judge._expected_config(rank, 2, launch)
                    if config_override is not None:
                        cfg = list(config_override(tid, rep_idx, rank, cfg))

                    stale_trials = 0
                    stale_cells = 0
                    stale_init = 0
                    other_mis = 0
                    warmup_mis = int(warmup_injections.get((tid, rep_idx, rank), 0))
                    witness = [-1, -1, -1, -1, -1, -1, -1]

                    inj = stale_injections.get((tid, rep_idx, rank))
                    if inj is not None:
                        w_round = int(inj["round_idx"])
                        w_trial = int(inj["trial_idx"])
                        w_cell = int(inj["cell_idx"])
                        flat_off = w_trial * total_cells + w_cell
                        w_exp = harness.WRITE_TAG_BASE + w_round * harness.ROUND_TAG_STRIDE + flat_off
                        w_init = harness.INIT_TAG_BASE + w_round * harness.ROUND_TAG_STRIDE + flat_off
                        w_obs = int(inj.get("observed_value", w_init))
                        stale_trials = int(inj.get("stale_trials", 1))
                        stale_cells = int(inj.get("stale_cells", 1))
                        stale_init = int(inj.get("stale_init", stale_cells if w_obs == w_init else 0))
                        other_mis = stale_cells - stale_init
                        witness = [w_round, w_trial, w_cell, w_cell // block_size, w_exp, w_obs, w_init]

                    stats = [
                        trials_per_rank,
                        cells_per_rank,
                        stale_trials,
                        stale_cells,
                        stale_init,
                        other_mis,
                        warmup_mis,
                    ]
                    if stats_override is not None:
                        stats = list(stats_override(tid, rep_idx, rank, stats))

                    for name, tensor in (
                        ("topology", _pack_int32(topo)),
                        ("config", _pack_int32(cfg)),
                        ("stats", _pack_int64(stats)),
                        ("first_witness", _pack_int64(witness)),
                    ):
                        key = f"rank{rank}/{name}"
                        digest = _write_tensor_blob(tdir, rank, name, tensor)
                        outs[key] = digest
                        distinct.setdefault(key, {})
                        distinct[key][digest] = distinct[key].get(digest, 0) + 1
                runs.append({"status": "ok", "exit_code": 0, "rank_status": ["ok", "ok"], "outputs": outs})
            meta = {
                "status": "ok",
                "ranks": test["ranks"],
                "launcher": test["launcher"],
                "repeats": test["repeats"],
                "runs": runs,
                "distinct": distinct,
            }

        if tid not in drop_platform_for:
            meta["platform"] = platform_record(test)
        (tdir / "meta.json").write_text(json.dumps(meta))

    (bundle / "manifest.json").write_text(json.dumps({
        "batch_id": batch["batch_id"],
        "protocol": 1,
        "mode": "dist",
        "request_commit": request_commit,
        "limits_exceeded": False,
        "tests": tests_status,
    }))
    if not omit_done:
        (bundle / "DONE").write_text("")
    return bundle


class BatchSchemaTests(unittest.TestCase):
    def test_batch_matches_generator_and_loads_under_gpurun(self):
        loaded = gpurun_run.load_batch(BATCH_DIR)
        generated = judge.build_batch_spec()
        self.assertEqual(loaded, generated)
        self.assertEqual(loaded["protocol"], 1)
        self.assertEqual(loaded["batch_id"], "d4-ring-a21-a22-litmus-001")
        self.assertEqual(loaded["mode"], "dist")
        self.assertIsNone(loaded["supersedes"])
        self.assertEqual(loaded["requires"], {"sm": 90, "gpus": 2, "nodes": 1, "env": "triton-dist"})
        self.assertEqual(
            [t["id"] for t in loaded["tests"]],
            [
                "a21_cumulative_fence/fixed",
                "a21_cumulative_fence/no_fence_control",
                "a22_signal_wait_acquire/no_post_wait_fence",
                "a22_signal_wait_acquire/with_post_wait_fence_control",
                "a21_a22_combined_ring/fixed",
            ],
        )
        for test in loaded["tests"]:
            self.assertEqual(test["ranks"], 2)
            self.assertEqual(test["launcher"], "triton-dist")
            self.assertGreaterEqual(test["repeats"], 3)
            self.assertEqual(test["entry"], judge.ENTRY)


class SourcePinTests(unittest.TestCase):
    def test_pinned_d4_sources_match_repository(self):
        digests = harness.verify_pinned_sources()
        self.assertEqual(digests["moe_reduce_rs_fixed.py"], harness.MOE_REDUCE_RS_FIXED_SHA256)
        self.assertEqual(digests["moe_reduce_rs.py"], harness.MOE_REDUCE_RS_ORIG_SHA256)
        self.assertEqual(digests["moe_utils.py"], harness.MOE_UTILS_SHA256)

    def test_corrupted_sha256_pin_fails(self):
        for idx, (label, rel, expected) in enumerate(harness.PINNED_SOURCES):
            with self.subTest(source=label):
                corrupted = list(harness.PINNED_SOURCES)
                corrupted[idx] = (label, rel, "0" * 64)
                with mock.patch.object(harness, "PINNED_SOURCES", tuple(corrupted)):
                    with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                        harness.verify_pinned_sources()

    def test_modified_pinned_file_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            for _label, rel, _expected in harness.PINNED_SOURCES:
                dst = tmp_root / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes((ROOT / rel).read_bytes())
            # Mutate moe_reduce_rs_fixed.py by 1 byte
            fixed_copy = tmp_root / harness.MOE_REDUCE_RS_FIXED_REL
            fixed_copy.write_bytes(fixed_copy.read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "moe_reduce_rs_fixed.py SHA-256 mismatch"):
                harness.verify_pinned_sources(root=tmp_root)

    def test_missing_pinned_file_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "missing"):
                harness.verify_pinned_sources(root=Path(tmp))

    def test_verify_pinned_module_checks_triton_dist_utils_sha256(self):
        with tempfile.TemporaryDirectory() as tmp:
            stub = Path(tmp) / "utils.py"
            stub.write_text("# stub triton_dist/utils.py\n")
            digest = sha256(stub.read_bytes()).hexdigest()
            mod = types.ModuleType("triton_dist.utils")
            mod.__file__ = str(stub)
            self.assertEqual(harness.verify_pinned_module(mod, digest, "triton_dist/utils.py"), digest)
            with self.assertRaisesRegex(ValueError, "triton_dist/utils.py SHA-256 mismatch"):
                harness.verify_pinned_module(mod, "0" * 64, "triton_dist/utils.py")
            no_file_mod = types.ModuleType("triton_dist.utils")
            with self.assertRaisesRegex(ValueError, "no __file__"):
                harness.verify_pinned_module(no_file_mod, digest, "triton_dist/utils.py")


class HarnessAndKernelTests(unittest.TestCase):
    def _mock_runtime(self, calls, utils_file, *, inject_stale_at=None, inject_warmup_err=False):
        """Build fake torch/triton/triton_dist modules that bind real kernels.py signatures."""
        fake_torch = _make_fake_torch(device_idx=0)
        freed = []

        class _FakeJitKernel:
            def __init__(self, fn):
                self.fn = fn

            def __getitem__(self, grid):
                def launch(*args, **kwargs):
                    bind_kw = {k: v for k, v in kwargs.items() if k not in ("num_warps", "num_stages")}
                    bound = inspect.signature(self.fn).bind(*args, **bind_kw)
                    calls.append((self.fn.__name__, grid, bound.arguments, kwargs))
                    if self.fn.__name__ == "d4_litmus_reader_kernel":
                        symm_payload = bound.arguments["symm_payload_ptr"]
                        warmup_sink = bound.arguments["warmup_sink_ptr"]
                        captured = bound.arguments["captured_ptr"]
                        n_trials = bound.arguments["N_TRIALS"]
                        total_cells = bound.arguments["TOTAL_CELLS"]
                        # Reader warmup sees pre-trial init_expected (currently in symm_payload)
                        warmup_sink.copy_(symm_payload)
                        if inject_warmup_err:
                            warmup_sink.data[0][0] = -999
                        # Post-wait reader observes write_expected (tag shift from INIT to WRITE)
                        delta = harness.WRITE_TAG_BASE - harness.INIT_TAG_BASE
                        captured.data = [[v + delta for v in row] for row in symm_payload.data]
                        if inject_stale_at is not None:
                            t_i, c_i = inject_stale_at
                            if 0 <= t_i < n_trials and 0 <= c_i < total_cells:
                                # Simulate stale read returning pre-trial initial sentinel
                                captured.data[t_i][c_i] = symm_payload.data[t_i][c_i]
                return launch

        triton_mod = types.ModuleType("triton")
        triton_lang = types.ModuleType("triton.language")
        triton_lang.constexpr = object
        triton_lang.int32 = "int32"
        triton_mod.language = triton_lang

        td_mod = types.ModuleType("triton_dist")
        td_mod.jit = lambda fn: _FakeJitKernel(fn)
        td_lang = types.ModuleType("triton_dist.language")
        td_extra = types.ModuleType("triton_dist.language.extra")
        td_shmem = types.ModuleType("triton_dist.language.extra.libshmem_device")
        td_shmem.NVSHMEM_CMP_EQ = 0
        td_shmem.NVSHMEM_SIGNAL_SET = 1
        td_extra.libshmem_device = td_shmem
        td_le = types.ModuleType("triton_dist.language.extra.language_extra")
        setattr(td_le, "__syncthreads", lambda: None)
        td_le.atomic_add = lambda *a, **kw: 0
        td_le.tid = lambda axis=0: 0
        td_cuda = types.ModuleType("triton_dist.language.extra.cuda")
        td_cuda_le = types.ModuleType("triton_dist.language.extra.cuda.language_extra")
        setattr(td_cuda_le, "__fence", lambda *a, **kw: None)

        td_utils = types.ModuleType("triton_dist.utils")
        td_utils.__file__ = str(utils_file)
        td_utils.NVSHMEM_SIGNAL_DTYPE = "uint64"
        td_utils.nvshmem_barrier_all_on_stream = mock.MagicMock()
        td_utils.nvshmem_create_tensor = lambda shape, dtype: fake_torch.zeros(shape, dtype=dtype, device="cuda:0")
        td_utils.nvshmem_free_tensor_sync = lambda buf: freed.append(buf)
        td_utils.finalize_distributed = mock.MagicMock()

        def make_group(rank):
            grp = types.SimpleNamespace(rank=lambda: rank, size=lambda: 2)
            td_utils.initialize_distributed = mock.MagicMock(return_value=grp)
            return grp

        td_mod.utils = td_utils
        modules = {
            "torch": fake_torch,
            "triton": triton_mod,
            "triton.language": triton_lang,
            "triton_dist": td_mod,
            "triton_dist.language": td_lang,
            "triton_dist.language.extra": td_extra,
            "triton_dist.language.extra.libshmem_device": td_shmem,
            "triton_dist.language.extra.language_extra": td_le,
            "triton_dist.language.extra.cuda": td_cuda,
            "triton_dist.language.extra.cuda.language_extra": td_cuda_le,
            "triton_dist.utils": td_utils,
        }
        return modules, td_utils, freed, make_group

    def test_harness_executes_all_five_variants_cleanly(self):
        batch = judge.build_batch_spec()
        with tempfile.TemporaryDirectory() as tmp:
            utils_stub = Path(tmp) / "utils.py"
            utils_stub.write_text("# stub triton_dist.utils\n")
            utils_sha = sha256(utils_stub.read_bytes()).hexdigest()
            for test in batch["tests"]:
                # Use small n_trials for fast pure-Python unit execution while keeping exact flags/CTAs.
                launch = dict(test["launch"], n_trials=4, n_rounds=4)
                for rank in (0, 1):
                    with self.subTest(test=test["id"], rank=rank):
                        calls = []
                        modules, td_utils, freed, make_group = self._mock_runtime(calls, utils_stub)
                        make_group(rank)
                        outputs = {
                            "topology": _FakeTensor([0] * 6, "int32"),
                            "config": _FakeTensor([0] * 10, "int32"),
                            "stats": _FakeTensor([0] * 7, "int64"),
                            "first_witness": _FakeTensor([0] * 7, "int64"),
                        }
                        env = {"WORLD_SIZE": "2", "LOCAL_WORLD_SIZE": "2", "LOCAL_RANK": str(rank)}
                        sys.modules.pop("d4_ring_a21_a22_litmus_001_kernels", None)
                        buf = io.StringIO()
                        with mock.patch.dict(sys.modules, modules), \
                                mock.patch.dict(os.environ, env), \
                                mock.patch.object(harness, "TRITON_DIST_UTILS_SHA256", utils_sha), \
                                contextlib.redirect_stdout(buf):
                            harness.run(rank, 2, {}, outputs, launch)
                        sys.modules.pop("d4_ring_a21_a22_litmus_001_kernels", None)

                        self.assertEqual(len(calls), 4)
                        writer_calls = [c for c in calls if c[0] == "d4_litmus_writer_kernel"]
                        reader_calls = [c for c in calls if c[0] == "d4_litmus_reader_kernel"]
                        self.assertEqual(len(writer_calls), 2)
                        self.assertEqual(len(reader_calls), 2)

                        for _, grid, bargs, kw in writer_calls:
                            self.assertEqual(grid, (launch["writer_ctas"],))
                            self.assertEqual(bargs["WRITER_COUNTER_ACQ_REL"], launch["writer_counter_acq_rel"])
                            self.assertEqual(bargs["WRITER_USE_FENCE"], launch["writer_use_fence"])
                            self.assertEqual(bargs["WRITER_EXTRA_SYS_FENCE"], launch["writer_extra_sys_fence"])
                            self.assertEqual(kw["num_warps"], 4)
                        for _, grid, bargs, kw in reader_calls:
                            self.assertEqual(grid, (launch["reader_ctas"],))
                            self.assertEqual(bargs["N_TILES"], launch["writer_ctas"])
                            self.assertEqual(bargs["READER_POST_WAIT_FENCE"], launch["reader_post_wait_fence"])
                            self.assertEqual(kw["num_warps"], 4)

                        total_cells = launch["writer_ctas"] * launch["block_size"]
                        self.assertEqual(outputs["topology"].data, [rank, 2, 2, 1, rank, 0])
                        self.assertEqual(outputs["config"].data, judge._expected_config(rank, 2, launch))
                        self.assertEqual(outputs["stats"].data, [8, 8 * total_cells, 0, 0, 0, 0, 0])
                        self.assertEqual(outputs["first_witness"].data, [-1, -1, -1, -1, -1, -1, -1])
                        self.assertEqual(len(freed), 3)
                        td_utils.finalize_distributed.assert_called_once_with()
                        self.assertIn(f"d4-ring-a21-a22-litmus rank {rank}:", buf.getvalue())

    def test_harness_rejects_mismatched_triton_dist_utils_sha256(self):
        test = judge.build_batch_spec()["tests"][0]
        launch = dict(test["launch"], n_trials=4, n_rounds=4)
        with tempfile.TemporaryDirectory() as tmp:
            utils_stub = Path(tmp) / "utils.py"
            utils_stub.write_text("# wrong content\n")
            calls = []
            modules, td_utils, _freed, make_group = self._mock_runtime(calls, utils_stub)
            make_group(0)
            outputs = {
                "topology": _FakeTensor([0] * 6, "int32"),
                "config": _FakeTensor([0] * 10, "int32"),
                "stats": _FakeTensor([0] * 7, "int64"),
                "first_witness": _FakeTensor([0] * 7, "int64"),
            }
            env = {"WORLD_SIZE": "2", "LOCAL_WORLD_SIZE": "2", "LOCAL_RANK": "0"}
            with mock.patch.dict(sys.modules, modules), mock.patch.dict(os.environ, env):
                with self.assertRaisesRegex(ValueError, "triton_dist/utils.py SHA-256 mismatch"):
                    harness.run(0, 2, {}, outputs, launch)
            td_utils.initialize_distributed.assert_not_called()

    def test_harness_records_stale_witness_when_reader_observes_init_sentinel(self):
        test = judge.build_batch_spec()["tests"][0]
        launch = dict(test["launch"], n_trials=4, n_rounds=4)
        with tempfile.TemporaryDirectory() as tmp:
            utils_stub = Path(tmp) / "utils.py"
            utils_stub.write_text("# stub triton_dist.utils\n")
            utils_sha = sha256(utils_stub.read_bytes()).hexdigest()
            calls = []
            modules, _td_utils, _freed, make_group = self._mock_runtime(
                calls, utils_stub, inject_stale_at=(2, 133)
            )
            make_group(1)  # rank 1 is reader on rounds 0 and 2
            outputs = {
                "topology": _FakeTensor([0] * 6, "int32"),
                "config": _FakeTensor([0] * 10, "int32"),
                "stats": _FakeTensor([0] * 7, "int64"),
                "first_witness": _FakeTensor([0] * 7, "int64"),
            }
            env = {"WORLD_SIZE": "2", "LOCAL_WORLD_SIZE": "2", "LOCAL_RANK": "1"}
            sys.modules.pop("d4_ring_a21_a22_litmus_001_kernels", None)
            with mock.patch.dict(sys.modules, modules), \
                    mock.patch.dict(os.environ, env), \
                    mock.patch.object(harness, "TRITON_DIST_UTILS_SHA256", utils_sha), \
                    contextlib.redirect_stdout(io.StringIO()):
                harness.run(1, 2, {}, outputs, launch)
            sys.modules.pop("d4_ring_a21_a22_litmus_001_kernels", None)

        total_cells = launch["writer_ctas"] * launch["block_size"]
        # Both reader rounds (round 0 and round 2) get the injected stale cell (2, 133)
        self.assertEqual(outputs["stats"].data, [8, 8 * total_cells, 2, 2, 2, 0, 0])
        flat_off = 2 * total_cells + 133
        self.assertEqual(
            outputs["first_witness"].data,
            [
                0,
                2,
                133,
                1,
                harness.WRITE_TAG_BASE + flat_off,
                harness.INIT_TAG_BASE + flat_off,
                harness.INIT_TAG_BASE + flat_off,
            ],
        )

    def test_kernel_bodies_execute_on_python_memory_model(self):
        """Run the actual Python AST bodies of both kernels in `kernels.py` on a 2-trial grid."""

        class _Vec(list):
            def __add__(self, other):
                if isinstance(other, list):
                    return _Vec(a + b for a, b in zip(self, other))
                return _Vec(a + other for a in self)

            def __radd__(self, other):
                return self.__add__(other)

            def to(self, _dtype):
                return self

        class _Ptr:
            def __init__(self, buf, offset=0):
                self.buf = buf
                self.offset = offset

            def __add__(self, off):
                if isinstance(off, list):
                    return [_Ptr(self.buf, self.offset + o) for o in off]
                return _Ptr(self.buf, self.offset + off)

        state = {"pid": 0, "npid": 1, "tid": 0}
        events = []

        tl_mod = types.ModuleType("triton.language")
        tl_mod.constexpr = object
        tl_mod.int32 = "int32"
        tl_mod.program_id = lambda axis=0: state["pid"]
        tl_mod.num_programs = lambda axis=0: state["npid"]
        tl_mod.arange = lambda lo, hi: _Vec(range(lo, hi))
        tl_mod.range = lambda lo, hi, step=1, loop_unroll_factor=1: range(lo, hi, step)
        tl_mod.load = lambda ptrs: _Vec(p.buf[p.offset] for p in ptrs)
        tl_mod.store = lambda ptrs, vals: [p.buf.__setitem__(p.offset, v) for p, v in zip(ptrs, vals)]

        triton_mod = types.ModuleType("triton")
        triton_mod.language = tl_mod

        td_mod = types.ModuleType("triton_dist")
        td_mod.jit = lambda fn: fn
        td_lang = types.ModuleType("triton_dist.language")
        td_lang.symm_at = lambda ptr, peer: ptr
        td_extra = types.ModuleType("triton_dist.language.extra")
        td_shmem = types.ModuleType("triton_dist.language.extra.libshmem_device")
        td_shmem.NVSHMEM_CMP_EQ = 0
        td_shmem.NVSHMEM_SIGNAL_SET = 1
        td_shmem.fence = lambda: events.append(("shmem_fence", state["pid"]))
        td_shmem.signal_op = lambda ptr, val, op, peer: (
            ptr.buf.__setitem__(ptr.offset, val),
            events.append(("signal_op", state["pid"], ptr.offset, val, op, peer)),
        )
        td_shmem.signal_wait_until = lambda ptr, cmp_op, val: events.append(
            ("signal_wait_until", state["pid"], ptr.offset, val)
        )
        td_extra.libshmem_device = td_shmem

        td_le = types.ModuleType("triton_dist.language.extra.language_extra")
        setattr(td_le, "__syncthreads", lambda: None)
        td_le.tid = lambda axis=0: state["tid"]

        def _atomic_add(ptr, val, scope="sys", semantic="acq_rel"):
            old = ptr.buf[ptr.offset]
            ptr.buf[ptr.offset] = old + val
            events.append(("atomic_add", state["pid"], ptr.offset, scope, semantic, old))
            return old

        td_le.atomic_add = _atomic_add
        td_cuda = types.ModuleType("triton_dist.language.extra.cuda")
        td_cuda_le = types.ModuleType("triton_dist.language.extra.cuda.language_extra")
        setattr(td_cuda_le, "__fence", lambda order, scope: events.append(("__fence", state["pid"], order, scope)))

        mods = {
            "triton": triton_mod,
            "triton.language": tl_mod,
            "triton_dist": td_mod,
            "triton_dist.language": td_lang,
            "triton_dist.language.extra": td_extra,
            "triton_dist.language.extra.libshmem_device": td_shmem,
            "triton_dist.language.extra.language_extra": td_le,
            "triton_dist.language.extra.cuda": td_cuda,
            "triton_dist.language.extra.cuda.language_extra": td_cuda_le,
        }
        sys.modules.pop("d4_ring_a21_a22_litmus_001_kernels", None)
        with mock.patch.dict(sys.modules, mods):
            kmod = harness.load_kernels_module()
            n_trials, writer_ctas, block_size = 2, 6, 8
            total_cells = writer_ctas * block_size
            symm_payload = [harness.INIT_TAG_BASE + i for i in range(n_trials * total_cells)]
            symm_signal = [0] * n_trials
            symm_ready = [0] * n_trials
            w_counter = [0] * n_trials
            r_counter = [0] * n_trials
            warmup_sink = [-1] * (n_trials * total_cells)
            captured = [-1] * (n_trials * total_cells)

            # Run 6 writer CTAs in fixed A21 mode
            state["npid"] = writer_ctas
            for pid in range(writer_ctas):
                state["pid"] = pid
                kmod.d4_litmus_writer_kernel(
                    _Ptr(symm_payload),
                    _Ptr(symm_signal),
                    _Ptr(symm_ready),
                    _Ptr(w_counter),
                    1,
                    harness.WRITE_TAG_BASE,
                    n_trials,
                    total_cells,
                    block_size,
                    True,
                    True,
                    False,
                )
            self.assertEqual(symm_signal, [1, 1])
            self.assertEqual(w_counter, [6, 6])
            self.assertEqual(symm_payload, [harness.WRITE_TAG_BASE + i for i in range(n_trials * total_cells)])
            # Only CTA 5 (the last arriver) invoked shmem_fence and signal_op
            fences = [e for e in events if e[0] == "shmem_fence"]
            self.assertEqual(fences, [("shmem_fence", 5), ("shmem_fence", 5)])

            # Run 6 reader CTAs in A22 no-post-wait-fence mode
            events.clear()
            state["npid"] = 6
            for pid in range(6):
                state["pid"] = pid
                kmod.d4_litmus_reader_kernel(
                    _Ptr(symm_payload),
                    _Ptr(symm_signal),
                    _Ptr(symm_ready),
                    _Ptr(r_counter),
                    _Ptr(warmup_sink),
                    _Ptr(captured),
                    0,
                    n_trials,
                    total_cells,
                    block_size,
                    writer_ctas,
                    False,
                )
            self.assertEqual(symm_ready, [1, 1])
            self.assertEqual(captured, [harness.WRITE_TAG_BASE + i for i in range(n_trials * total_cells)])
            # Phase 1 warmup fence only (by last arriver CTA 5), zero Phase 2 post-wait fences
            phase2_fences = [e for e in events if e[0] == "__fence" and e[1] != 5]
            self.assertEqual(phase2_fences, [])
        sys.modules.pop("d4_ring_a21_a22_litmus_001_kernels", None)

    def test_validate_launch_rejects_mismatched_variant_flags(self):
        test = judge.build_batch_spec()["tests"][0]
        bad_launch = dict(test["launch"], writer_use_fence=False)
        env = {"WORLD_SIZE": "2", "LOCAL_WORLD_SIZE": "2", "LOCAL_RANK": "0"}
        with mock.patch.dict(os.environ, env):
            with self.assertRaisesRegex(ValueError, "disagree with VARIANT_SPECS"):
                harness.validate_launch(0, 2, bad_launch)


class JudgeTests(unittest.TestCase):
    def _assert_no_refuted_key_anywhere(self, obj):
        if isinstance(obj, dict):
            self.assertNotIn("refuted", obj)
            for value in obj.values():
                self._assert_no_refuted_key_anywhere(value)
        elif isinstance(obj, list):
            for item in obj:
                self._assert_no_refuted_key_anywhere(item)

    def test_passing_bundle_observed_consistent(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = _make_synthetic_bundle(tmp)
            report = judge.judge_bundle(BATCH_DIR, bundle, request_commit="a" * 40)
            self.assertTrue(report["ok"], report)
            self._assert_no_refuted_key_anywhere(report)
            boundary = report["interpretation_boundary"]
            self.assertIn("cannot prove hardware ordering", boundary)
            self.assertIn("owner decision", boundary)
            self.assertIn(
                "A read of the initial value after the signal is a counterexample to the "
                "litmus pattern's ordering on the recorded GPU, driver, and NVSHMEM "
                "version; whether and how it bears on A21 or A22 is an owner question.",
                boundary,
            )
            self.assertIn(
                "if a21_cumulative_fence/no_fence_control is also 'observed_consistent', "
                "the batch has not shown that it can detect reordering on that platform",
                boundary,
            )
            self.assertNotIn("refute", boundary.lower())

            sens = report["sensitivity"]
            self.assertEqual(sens["negative_control_id"], "a21_cumulative_fence/no_fence_control")
            self.assertEqual(sens["negative_control_observation"], "observed_consistent")
            self.assertEqual(sens["negative_control_stale_init_sentinel_cells"], 0)
            self.assertFalse(sens["sensitivity_demonstrated"])
            self.assertEqual(
                sens["assumption_under_test_observations"],
                {
                    "a21_cumulative_fence/fixed": "observed_consistent",
                    "a22_signal_wait_acquire/no_post_wait_fence": "observed_consistent",
                    "a21_a22_combined_ring/fixed": "observed_consistent",
                },
            )
            rendered = judge.render_markdown(report)
            self.assertIn("Sensitivity vs. assumptions under test:", rendered)
            self.assertIn("a21_cumulative_fence/no_fence_control", rendered)
            self.assertIn("sensitivity_demonstrated=no", rendered)

            for entry in report["tests"]:
                self.assertEqual(entry["observation"], "observed_consistent")
                self.assertTrue(entry["ok"])
                self.assertIn("counterexample_observed", entry)
                self.assertIs(entry["counterexample_observed"], False)
                self.assertNotIn("refuted", entry)
                self.assertEqual(entry["totals"]["stale_cells"], 0)
                self.assertEqual(entry["totals"]["stale_init_sentinel_cells"], 0)
                self.assertEqual(entry["totals"]["other_mismatch_cells"], 0)
                self.assertEqual(entry["totals"]["trials_checked"], 3 * 4 * 1024)
            json_buf = io.StringIO()
            with contextlib.redirect_stdout(json_buf):
                rc = judge.main([str(bundle), "--request-commit", "a" * 40, "--json"])
            self.assertEqual(rc, 0)
            parsed_json = json.loads(json_buf.getvalue())
            self._assert_no_refuted_key_anywhere(parsed_json)
            for entry in parsed_json["tests"]:
                self.assertIs(entry["counterexample_observed"], False)
                self.assertNotIn("refuted", entry)
            with contextlib.redirect_stdout(io.StringIO()):
                rc = judge.main([str(bundle), "--request-commit", "a" * 40])
            self.assertEqual(rc, 0)

    def test_stale_init_on_assumption_under_test_records_reordering_and_exits_1(self):
        for tid in (
            "a21_cumulative_fence/fixed",
            "a22_signal_wait_acquire/no_post_wait_fence",
            "a21_a22_combined_ring/fixed",
        ):
            with self.subTest(test=tid), tempfile.TemporaryDirectory() as tmp:
                # rank 1 is reader on round 0 (0->1)
                bundle = _make_synthetic_bundle(
                    tmp,
                    stale_injections={(tid, 1, 1): {"round_idx": 0, "trial_idx": 17, "cell_idx": 5}},
                )
                report = judge.judge_bundle(BATCH_DIR, bundle)
                self.assertFalse(report["ok"])
                self._assert_no_refuted_key_anywhere(report)
                entry = next(e for e in report["tests"] if e["id"] == tid)
                self.assertEqual(entry["observation"], "observed_reordering")
                self.assertIs(entry["counterexample_observed"], True)
                self.assertNotIn("refuted", entry)
                self.assertFalse(entry["ok"])
                self.assertEqual(entry["totals"]["stale_trials"], 1)
                self.assertEqual(entry["totals"]["stale_cells"], 1)
                self.assertEqual(entry["totals"]["stale_init_sentinel_cells"], 1)
                self.assertEqual(entry["totals"]["other_mismatch_cells"], 0)
                self.assertEqual(len(entry["first_witnesses"]), 1)
                w = entry["first_witnesses"][0]
                self.assertEqual((w["repeat"], w["writer_rank"], w["reader_rank"]), (1, 0, 1))
                self.assertEqual((w["round_idx"], w["trial_idx"], w["cell_idx"]), (0, 17, 5))
                self.assertNotEqual(w["observed_value"], w["expected_value"])
                self.assertEqual(w["observed_value"], w["initial_sentinel"])
                self.assertEqual(report["sensitivity"]["assumption_under_test_observations"][tid], "observed_reordering")
                with contextlib.redirect_stdout(io.StringIO()):
                    rc = judge.main([str(bundle)])
                self.assertEqual(rc, 1)

    def test_stale_init_on_strong_control_reports_control_anomaly(self):
        tid = "a22_signal_wait_acquire/with_post_wait_fence_control"
        with tempfile.TemporaryDirectory() as tmp:
            bundle = _make_synthetic_bundle(
                tmp,
                stale_injections={(tid, 1, 1): {"round_idx": 0, "trial_idx": 17, "cell_idx": 5}},
            )
            report = judge.judge_bundle(BATCH_DIR, bundle)
            self.assertFalse(report["ok"])
            self._assert_no_refuted_key_anywhere(report)
            entry = next(e for e in report["tests"] if e["id"] == tid)
            self.assertEqual(entry["observation"], "control_anomaly")
            self.assertFalse(entry["ok"])
            self.assertIs(entry["counterexample_observed"], False)
            self.assertNotIn("refuted", entry)
            self.assertEqual(entry["totals"]["stale_init_sentinel_cells"], 1)
            self.assertEqual(entry["totals"]["other_mismatch_cells"], 0)
            self.assertEqual(len(entry["first_witnesses"]), 1)
            self.assertEqual(report["sensitivity"]["strong_control_observations"][tid], "control_anomaly")
            with contextlib.redirect_stdout(io.StringIO()):
                rc = judge.main([str(bundle)])
            self.assertEqual(rc, 1)

    def test_other_mismatch_observed_minus_one_is_protocol_error_not_reordering(self):
        for tid in (
            "a21_cumulative_fence/fixed",
            "a21_cumulative_fence/no_fence_control",
            "a22_signal_wait_acquire/with_post_wait_fence_control",
        ):
            with self.subTest(test=tid), tempfile.TemporaryDirectory() as tmp:
                bundle = _make_synthetic_bundle(
                    tmp,
                    stale_injections={
                        (tid, 0, 1): {
                            "round_idx": 0,
                            "trial_idx": 3,
                            "cell_idx": 7,
                            "observed_value": -1,
                            "stale_trials": 1,
                            "stale_cells": 1,
                            "stale_init": 0,
                        }
                    },
                )
                report = judge.judge_bundle(BATCH_DIR, bundle)
                self.assertFalse(report["ok"])
                self._assert_no_refuted_key_anywhere(report)
                entry = next(e for e in report["tests"] if e["id"] == tid)
                self.assertEqual(entry["observation"], "protocol_error")
                self.assertFalse(entry["ok"])
                self.assertIs(entry["counterexample_observed"], False)
                self.assertNotIn("refuted", entry)
                self.assertEqual(entry["totals"]["stale_init_sentinel_cells"], 0)
                self.assertEqual(entry["totals"]["other_mismatch_cells"], 1)
                self.assertTrue(any("other_mismatch_count=1" in e for e in entry["errors"]))
                with contextlib.redirect_stdout(io.StringIO()):
                    rc = judge.main([str(bundle)])
                self.assertEqual(rc, 1)

    def test_truncated_total_trials_checked_fails_with_protocol_error(self):
        tid = "a21_cumulative_fence/fixed"
        with tempfile.TemporaryDirectory() as tmp:
            bundle = _make_synthetic_bundle(
                tmp,
                stats_override=lambda cur_tid, rep, rank, stats: (
                    [stats[0] - 1] + stats[1:]
                    if cur_tid == tid and rep == 0 and rank == 0
                    else stats
                ),
            )
            report = judge.judge_bundle(BATCH_DIR, bundle)
            self.assertFalse(report["ok"])
            self._assert_no_refuted_key_anywhere(report)
            entry = next(e for e in report["tests"] if e["id"] == tid)
            self.assertEqual(entry["observation"], "protocol_error")
            self.assertFalse(entry["ok"])
            self.assertIs(entry["counterexample_observed"], False)
            self.assertNotIn("refuted", entry)
            self.assertTrue(any("total_trials_checked" in e for e in entry["errors"]))
            with contextlib.redirect_stdout(io.StringIO()):
                rc = judge.main([str(bundle)])
            self.assertEqual(rc, 1)

    def test_stale_payload_on_negative_control_records_reordering_without_failing_bundle(self):
        tid = "a21_cumulative_fence/no_fence_control"
        with tempfile.TemporaryDirectory() as tmp:
            bundle = _make_synthetic_bundle(
                tmp,
                stale_injections={(tid, 0, 0): {"round_idx": 1, "trial_idx": 9, "cell_idx": 260, "stale_cells": 3}},
            )
            report = judge.judge_bundle(BATCH_DIR, bundle)
            self.assertTrue(report["ok"], report)
            self._assert_no_refuted_key_anywhere(report)
            entry = next(e for e in report["tests"] if e["id"] == tid)
            self.assertEqual(entry["observation"], "observed_reordering")
            self.assertIs(entry["counterexample_observed"], False)
            self.assertNotIn("refuted", entry)
            self.assertTrue(entry["ok"])
            self.assertEqual(entry["totals"]["stale_cells"], 3)
            self.assertEqual(entry["totals"]["stale_init_sentinel_cells"], 3)
            self.assertEqual(entry["totals"]["other_mismatch_cells"], 0)
            self.assertEqual(entry["first_witnesses"][0]["writer_cta_idx"], 2)
            self.assertEqual(report["sensitivity"]["negative_control_observation"], "observed_reordering")
            self.assertTrue(report["sensitivity"]["sensitivity_demonstrated"])
            self.assertIn("sensitivity_demonstrated=yes", judge.render_markdown(report))
            with contextlib.redirect_stdout(io.StringIO()):
                rc = judge.main([str(bundle)])
            self.assertEqual(rc, 0)

    def test_warmup_mismatch_fails_with_protocol_error(self):
        tid = "a22_signal_wait_acquire/no_post_wait_fence"
        with tempfile.TemporaryDirectory() as tmp:
            bundle = _make_synthetic_bundle(tmp, warmup_injections={(tid, 0, 1): 4})
            report = judge.judge_bundle(BATCH_DIR, bundle)
            self.assertFalse(report["ok"])
            self._assert_no_refuted_key_anywhere(report)
            entry = next(e for e in report["tests"] if e["id"] == tid)
            self.assertEqual(entry["observation"], "protocol_error")
            self.assertIs(entry["counterexample_observed"], False)
            self.assertNotIn("refuted", entry)
            self.assertTrue(any("warmup_mismatch_count=4" in e for e in entry["errors"]))
            with contextlib.redirect_stdout(io.StringIO()):
                rc = judge.main([str(bundle)])
            self.assertEqual(rc, 1)

    def test_rejects_missing_done_platform_and_request_commit(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = _make_synthetic_bundle(tmp, omit_done=True)
            with self.assertRaisesRegex(judge.BundleError, "DONE"):
                judge.judge_bundle(BATCH_DIR, bundle)
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(judge.main([str(bundle)]), 2)

        with tempfile.TemporaryDirectory() as tmp:
            bundle = _make_synthetic_bundle(tmp, drop_platform_for=("a21_cumulative_fence/fixed",))
            with self.assertRaisesRegex(judge.BundleError, "platform"):
                judge.judge_bundle(BATCH_DIR, bundle)

        with tempfile.TemporaryDirectory() as tmp:
            bundle = _make_synthetic_bundle(tmp, request_commit="a" * 40)
            with self.assertRaisesRegex(judge.BundleError, "request_commit"):
                judge.judge_bundle(BATCH_DIR, bundle, request_commit="b" * 40)

        with tempfile.TemporaryDirectory() as tmp:
            bundle = _make_synthetic_bundle(tmp, drop_env_version="nvshmem_library")
            with self.assertRaisesRegex(judge.BundleError, "nvshmem_library"):
                judge.judge_bundle(BATCH_DIR, bundle)

    def test_rejects_config_mismatch_and_non_ok_status(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = _make_synthetic_bundle(
                tmp,
                config_override=lambda tid, rep, rank, cfg: (
                    cfg[:8] + [0, cfg[9]] if tid == "a21_cumulative_fence/fixed" and rep == 0 and rank == 0 else cfg
                ),
            )
            report = judge.judge_bundle(BATCH_DIR, bundle)
            self.assertFalse(report["ok"])
            self._assert_no_refuted_key_anywhere(report)
            entry = next(e for e in report["tests"] if e["id"] == "a21_cumulative_fence/fixed")
            self.assertEqual(entry["observation"], "protocol_error")
            self.assertIs(entry["counterexample_observed"], False)
            self.assertNotIn("refuted", entry)
            self.assertTrue(any("config" in e for e in entry["errors"]))

        with tempfile.TemporaryDirectory() as tmp:
            bundle = _make_synthetic_bundle(tmp, status_override={"a21_a22_combined_ring/fixed": "timeout"})
            report = judge.judge_bundle(BATCH_DIR, bundle)
            self.assertFalse(report["ok"])
            self._assert_no_refuted_key_anywhere(report)
            entry = next(e for e in report["tests"] if e["id"] == "a21_a22_combined_ring/fixed")
            self.assertEqual(entry["observation"], "non_ok_status")
            self.assertIs(entry["counterexample_observed"], False)
            self.assertNotIn("refuted", entry)


if __name__ == "__main__":
    unittest.main()
