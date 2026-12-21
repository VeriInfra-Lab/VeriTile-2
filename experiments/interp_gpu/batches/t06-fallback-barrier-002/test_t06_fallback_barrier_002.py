"""CPU-only unit tests for GPU batch `t06-fallback-barrier-002` (supersedes `t06-fallback-barrier-001` for Issue #2532; original Issue #2496)."""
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
for _p in (str(SCRIPTS), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from gpurun import run as gpurun_run  # noqa: E402
from interp import tensorfile  # noqa: E402
from interp.tensorfile import Tensor  # noqa: E402
import harness  # noqa: E402
import judge  # noqa: E402


class _FakeInt32Buffer:
    """Minimal contiguous int32 tensor supporting slicing, base pointer tracking, and in-place writes."""

    _next_ptr = 0x100000

    def __init__(self, values, *, base=None, offset=0, device="cuda:0"):
        if base is None:
            self._storage = [int(v) for v in values]
            self._offset = 0
            self._length = len(self._storage)
            self._ptr = _FakeInt32Buffer._next_ptr
            _FakeInt32Buffer._next_ptr += 0x1000
        else:
            self._storage = base._storage
            self._offset = base._offset + offset
            self._length = len(values)
            self._ptr = base._ptr + offset * 4
        self.dtype = "int32"
        self.device = device

    @property
    def shape(self):
        return (self._length,)

    def numel(self):
        return self._length

    def is_contiguous(self):
        return True

    def data_ptr(self):
        return self._ptr

    def fill_(self, val):
        for i in range(self._length):
            self._storage[self._offset + i] = int(val)
        return self

    def copy_(self, other):
        vals = other.tolist() if isinstance(other, _FakeInt32Buffer) else [int(v) for v in other]
        if len(vals) != self._length:
            raise ValueError(f"copy_ length mismatch: {len(vals)} != {self._length}")
        for i, v in enumerate(vals):
            self._storage[self._offset + i] = int(v)
        return self

    def tolist(self):
        return list(self._storage[self._offset : self._offset + self._length])

    def __getitem__(self, key):
        if isinstance(key, slice):
            start, stop, step = key.indices(self._length)
            if step != 1:
                raise ValueError("only unit stride slices supported")
            return _FakeInt32Buffer(
                self._storage[self._offset + start : self._offset + stop],
                base=self,
                offset=start,
                device=self.device,
            )
        return self._storage[self._offset + key]


def _make_fake_runtime(tmp_dir, *, rank=0, ranks=2, initial_p2p_atomic=True, shadow_parent=False):
    """Build mocked `torch`, `triton_dist.utils`, and `triton_dist.kernels.nvidia.common_ops`."""
    events = []
    stub_files = {}
    for fname in ("utils.py", "common_ops.py"):
        path = Path(tmp_dir) / fname
        payload = f"# synthetic pinned {fname}\n".encode()
        path.write_bytes(payload)
        stub_files[fname] = (str(path), sha256(payload).hexdigest())

    fake_torch = types.ModuleType("torch")
    fake_torch.int32 = "int32"
    fake_torch.tensor = lambda vals, dtype=None, device="cuda:0": _FakeInt32Buffer(vals, device=device)
    fake_torch.cuda = types.SimpleNamespace(
        current_device=lambda: rank,
        current_stream=lambda: "stream0",
        synchronize=lambda: events.append("cuda.synchronize"),
    )

    td_pkg = types.ModuleType("triton_dist")
    td_utils = types.ModuleType("triton_dist.utils")
    td_utils.__file__ = stub_files["utils.py"][0]
    td_utils.initialize_distributed = mock.Mock(
        return_value=types.SimpleNamespace(rank=lambda: rank, size=lambda: ranks)
    )
    td_utils.finalize_distributed = mock.Mock(side_effect=lambda: events.append("finalize_distributed"))
    td_utils.nvshmem_barrier_all_on_stream = mock.Mock(
        side_effect=lambda stream=None: events.append("nvshmem_barrier")
    )

    allocated = []

    def _create_tensor(shape, dtype):
        size = int(shape[0])
        buf = _FakeInt32Buffer([0] * size, device=f"cuda:{rank}")
        allocated.append(buf)
        events.append(("nvshmem_create_tensor", size))
        return buf

    def _free_tensor(tensor):
        events.append(("nvshmem_free_tensor_sync", tensor.data_ptr(), tensor.numel()))

    td_utils.nvshmem_create_tensor = mock.Mock(side_effect=_create_tensor)
    td_utils.nvshmem_free_tensor_sync = mock.Mock(side_effect=_free_tensor)

    def _orig_supports_p2p():
        events.append("orig_supports_p2p_native_atomic")
        return initial_p2p_atomic

    td_utils.supports_p2p_native_atomic = _orig_supports_p2p

    kernels_pkg = types.ModuleType("triton_dist.kernels")
    nvidia_pkg = types.ModuleType("triton_dist.kernels.nvidia")
    common_ops = types.ModuleType("triton_dist.kernels.nvidia.common_ops")
    common_ops.__file__ = stub_files["common_ops.py"][0]
    common_ops.supports_p2p_native_atomic = _orig_supports_p2p

    class _FakeBarrierAllContext:
        def __init__(self, is_intra_node):
            self.is_intra_node = is_intra_node
            self.target_value = 1
            if self.is_intra_node:
                self.rank = rank
                self.local_rank = rank
                self.num_local_ranks = ranks
                self.symm_barrier = td_utils.nvshmem_create_tensor((self.num_local_ranks,), fake_torch.int32)
                self.symm_barrier.fill_(0)
                td_utils.nvshmem_barrier_all_on_stream(fake_torch.cuda.current_stream())
                events.append("BarrierAllContext.__init__")

        def finalize(self):
            if self.is_intra_node:
                events.append(("BarrierAllContext.finalize", self.symm_barrier.data_ptr(), self.symm_barrier.numel()))
                td_utils.nvshmem_free_tensor_sync(self.symm_barrier)

    class _FakeKernel:
        def __init__(self, name, fn):
            self.name = name
            self._fn = fn

        def __getitem__(self, grid):
            def _launch(*args, **kwargs):
                events.append((self.name, grid, len(args)))
                return self._fn(*args, **kwargs)

            return _launch

    def _run_k15(local_rank, r, num_ranks, symm_flags, target_value):
        # Emulate K15 (`CO:184-196`): write `target_value` to bank 0 `[0, num_ranks)`
        # and bank 1 `[num_ranks, 2 * num_ranks)` inside the backing storage.
        for bank in (0, num_ranks):
            for idx in range(num_ranks):
                symm_flags._storage[symm_flags._offset + bank + idx] = int(target_value)

    def _run_k11(local_rank, r, num_ranks, symm_flags):
        # Emulate atomic CAS barrier touching only `[0, num_ranks)` and resetting to 0.
        for idx in range(num_ranks):
            symm_flags._storage[symm_flags._offset + idx] = 0

    common_ops.BarrierAllContext = _FakeBarrierAllContext
    common_ops.barrier_all_intra_node_non_atomic_block = _FakeKernel("k15_non_atomic", _run_k15)
    common_ops.barrier_all_intra_node_atomic_cas_block = _FakeKernel("k11_atomic_cas", _run_k11)

    def _barrier_all_on_stream(ctx, stream=None):
        if ctx is None or not ctx.is_intra_node:
            return td_utils.nvshmem_barrier_all_on_stream(stream)
        if common_ops.supports_p2p_native_atomic():
            common_ops.barrier_all_intra_node_atomic_cas_block[(1,)](
                ctx.local_rank, ctx.rank, ctx.num_local_ranks, ctx.symm_barrier
            )
        else:
            common_ops.barrier_all_intra_node_non_atomic_block[(1,)](
                ctx.local_rank, ctx.rank, ctx.num_local_ranks, ctx.symm_barrier, ctx.target_value
            )
            ctx.target_value += 1

    common_ops.barrier_all_on_stream = _barrier_all_on_stream

    if shadow_parent:
        def _shadow(*_a, **_kw):
            raise AssertionError("parent attribute must not shadow importlib.import_module")

        td_pkg.utils = _shadow
        nvidia_pkg.common_ops = _shadow
    else:
        td_pkg.utils = td_utils
        nvidia_pkg.common_ops = common_ops
    td_pkg.kernels = kernels_pkg
    kernels_pkg.nvidia = nvidia_pkg

    mods = {
        "torch": fake_torch,
        "triton_dist": td_pkg,
        "triton_dist.utils": td_utils,
        "triton_dist.kernels": kernels_pkg,
        "triton_dist.kernels.nvidia": nvidia_pkg,
        "triton_dist.kernels.nvidia.common_ops": common_ops,
    }
    return mods, stub_files, events


def _int32_tensor(values):
    data = b"".join(struct.pack("<i", int(v)) for v in values)
    return Tensor("int32", (len(values),), data)


def _valid_platform(repeats, ranks=2, atomic_val=True, nvlink_val=18):
    transports = [
        [
            {"names": ["P2P"], "bitmap": 1, "reach": [[3], [3]]}
            for _rank in range(ranks)
        ]
        for _rep in range(repeats)
    ]
    return {
        "devices": list(range(ranks)),
        "cudaDevP2PAttrNativeAtomicSupported": {"0->1": atomic_val, "1->0": atomic_val},
        "nvlink": {"0->1": nvlink_val, "1->0": nvlink_val},
        "nvshmem_transport": transports,
    }


def _valid_env():
    return {
        "gpus": [
            {"name": "NVIDIA H800", "sm": 90, "memory_mib": 81559},
            {"name": "NVIDIA H800", "sm": 90, "memory_mib": 81559},
        ],
        "nodes": 1,
        "driver": "550.90.07",
        "cuda": "12.4",
        "python": "3.11.9",
        "versions": {
            "torch": "2.4.0+cu124",
            "triton": "3.0.0",
            "triton_dist": "3.2.0+git7908e4e",
            "nvshmem_library": "3.6.5",
            "nvshmem_bindings": "3.6.5",
        },
        "env": "triton-dist",
    }


def _write_synthetic_bundle(
    bundle_dir,
    batch,
    *,
    request_commit="a" * 40,
    repro_guard_fn=None,
    control_guard_fn=None,
    dispatch_override=None,
    flags_override=None,
    topo_override=None,
    status_override=None,
    short_repeats_for=None,
    platform_override=None,
    env_override=None,
    write_done=True,
):
    """Build a synthetic protocol-1 result bundle on disk for judge testing."""
    bundle_dir = Path(bundle_dir)
    bundle_dir.mkdir(parents=True, exist_ok=True)
    status_override = status_override or {}
    short_repeats_for = short_repeats_for or {}
    platform_override = platform_override or {}

    env_info = _valid_env()
    if env_override:
        env_info.update(env_override)
    (bundle_dir / "env.json").write_text(json.dumps(env_info, indent=2))

    manifest_tests = {}
    for test in batch["tests"]:
        tid = test["id"]
        launch = test["launch"]
        variant = launch["variant"]
        alloc_words = int(launch["alloc_words"])
        guard_words = int(launch["guard_words"])
        rounds = int(launch["rounds"])
        ranks = int(test["ranks"])
        req_repeats = int(test["repeats"])
        status = status_override.get(tid, "ok")
        manifest_tests[tid] = status

        tdir = bundle_dir / tid
        tdir.mkdir(parents=True, exist_ok=True)

        if status != "ok":
            meta = {
                "status": status,
                "ranks": ranks,
                "launcher": test["launcher"],
                "repeats": req_repeats,
                "runs": [],
                "platform": platform_override.get(tid, _valid_platform(req_repeats, ranks=ranks)),
            }
            if status == "runtime_error":
                meta["runs"] = [{
                    "status": "runtime_error",
                    "exit_code": 1,
                    "rank_status": ["runtime_error"] * ranks,
                    "outputs": {},
                }]
                meta["platform"] = {
                    "devices": list(range(ranks)),
                    "cudaDevP2PAttrNativeAtomicSupported": {"0->1": True, "1->0": True},
                    "nvlink": {"0->1": 18, "1->0": 18},
                    "nvshmem_transport": [None],
                }
            (tdir / "meta.json").write_text(json.dumps(meta, indent=2))
            continue

        short_cfg = short_repeats_for.get(tid)
        actual_repeats = short_cfg.get("len_runs", req_repeats) if short_cfg else req_repeats
        meta_repeats = short_cfg.get("meta_repeats", actual_repeats) if short_cfg else req_repeats
        fail_rep = short_cfg.get("fail_repeat") if short_cfg else None

        runs = []
        distinct = {}
        canaries = harness.guard_canaries(guard_words)

        for rep in range(actual_repeats):
            if fail_rep is not None and rep == fail_rep:
                runs.append({
                    "status": "runtime_error",
                    "exit_code": 1,
                    "rank_status": ["ok", "runtime_error"],
                    "outputs": {},
                })
                continue
            outs_map = {}
            for rank in range(ranks):
                topo_vals = [rank, ranks, ranks, 1, rank, rank]
                if topo_override and (tid, rep, rank) in topo_override:
                    topo_vals = topo_override[(tid, rep, rank)]

                disp_vals = [rank, ranks, ranks, alloc_words, guard_words, 1, 0, rounds, 0, 1 + rounds]
                if dispatch_override and (tid, rep, rank) in dispatch_override:
                    disp_vals = dispatch_override[(tid, rep, rank)]

                flag_vals = [rounds] * alloc_words
                if flags_override and (tid, rep, rank) in flags_override:
                    flag_vals = flags_override[(tid, rep, rank)]

                if variant == "n_word_oob_repro":
                    default_guard = [rounds] * ranks + canaries[ranks:]
                    guard_vals = repro_guard_fn(rep, rank, list(default_guard)) if repro_guard_fn else default_guard
                else:
                    default_guard = list(canaries)
                    guard_vals = control_guard_fn(rep, rank, list(default_guard)) if control_guard_fn else default_guard

                for name, vals in (
                    ("topology", topo_vals),
                    ("dispatch", disp_vals),
                    ("flags_final", flag_vals),
                    ("guard_final", guard_vals),
                ):
                    tensor = _int32_tensor(vals)
                    digest = tensor.sha256()
                    key = f"rank{rank}/{name}"
                    outs_map[key] = digest
                    distinct.setdefault(key, {})
                    distinct[key][digest] = distinct[key].get(digest, 0) + 1
                    out_path = tdir / "out" / key / f"{digest}.tensor"
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    if not out_path.exists():
                        tensorfile.write(out_path, tensor)
            runs.append({
                "status": "ok",
                "exit_code": 0,
                "rank_status": ["ok"] * ranks,
                "outputs": outs_map,
            })

        meta = {
            "status": "ok",
            "ranks": ranks,
            "launcher": test["launcher"],
            "repeats": meta_repeats,
            "inputs": {},
            "runs": runs,
            "distinct": distinct,
            "platform": platform_override.get(tid, _valid_platform(req_repeats, ranks=ranks)),
        }
        (tdir / "meta.json").write_text(json.dumps(meta, indent=2))

    manifest = {
        "batch_id": batch["batch_id"],
        "protocol": 1,
        "mode": "dist",
        "request_commit": request_commit,
        "env_mismatch": [],
        "limits_exceeded": False,
        "tests": manifest_tests,
    }
    (bundle_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    if write_done:
        (bundle_dir / "DONE").write_text("")
    return bundle_dir


class BatchManifestAndDocsTests(unittest.TestCase):
    def test_batch_json_matches_builder_and_loads_through_gpurun(self):
        on_disk = json.loads((HERE / "batch.json").read_text())
        self.assertEqual(on_disk, judge.build_batch_spec())
        loaded = gpurun_run.load_batch(HERE)
        self.assertEqual(loaded["batch_id"], "t06-fallback-barrier-002")
        self.assertEqual(loaded["mode"], "dist")
        self.assertEqual(loaded["supersedes"], "t06-fallback-barrier-001")
        self.assertEqual(loaded["requires"], {"sm": 90, "gpus": 2, "nodes": 1, "env": "triton-dist"})
        self.assertEqual([t["id"] for t in loaded["tests"]], [judge.REPRO_TEST_ID, judge.CONTROL_TEST_ID])
        for test in loaded["tests"]:
            self.assertEqual(test["ranks"], 2)
            self.assertEqual(test["launcher"], "triton-dist")
            self.assertEqual(test["repeats"], 10)
            self.assertEqual(test["ledger_rows"], ["K15", "K16"])

    def test_pinned_repo_files_match_declared_sha256(self):
        harness.verify_pinned_file(
            harness.T06_FALLBACK_PATH, harness.T06_FALLBACK_SHA256, "T06 common_ops_fallback.py"
        )
        harness.verify_pinned_file(
            harness.T06_HOST_PATH, harness.T06_HOST_SHA256, "T06 06-inter-node-reduce-scatter.py"
        )

    def test_docs_and_notes_state_predictions_exclusive_pair_no_and_1709_boundary(self):
        readme = (HERE / "README.md").read_text()
        notes = "\n".join(json.loads((HERE / "batch.json").read_text())["notes"])
        for text in (readme, notes):
            self.assertIn("Exclusive pair: no, no timing", text)
            self.assertIn("k15_host_n_word_allocation_oob", text)
            self.assertIn("#1709", text)
            self.assertIn("K15", text)
            self.assertIn("K16", text)
            self.assertNotIn("b" + "ug", text.lower())


class HarnessExecutionTests(unittest.TestCase):
    def _run_variant(self, variant, *, rank=0, shadow_parent=False):
        batch = judge.build_batch_spec()
        test = next(t for t in batch["tests"] if t["launch"]["variant"] == variant)
        alloc_words = test["launch"]["alloc_words"]
        guard_words = test["launch"]["guard_words"]
        outputs = {
            "topology": _FakeInt32Buffer([judge.INT32_SENTINEL] * 6, device=f"cuda:{rank}"),
            "dispatch": _FakeInt32Buffer([judge.INT32_SENTINEL] * 10, device=f"cuda:{rank}"),
            "flags_final": _FakeInt32Buffer([judge.INT32_SENTINEL] * alloc_words, device=f"cuda:{rank}"),
            "guard_final": _FakeInt32Buffer([judge.INT32_SENTINEL] * guard_words, device=f"cuda:{rank}"),
        }
        env = {"WORLD_SIZE": "2", "LOCAL_WORLD_SIZE": "2", "LOCAL_RANK": str(rank)}
        with tempfile.TemporaryDirectory() as tmp:
            mods, stub_files, events = _make_fake_runtime(
                tmp, rank=rank, ranks=2, initial_p2p_atomic=True, shadow_parent=shadow_parent
            )
            orig_common_p2p = mods["triton_dist.kernels.nvidia.common_ops"].supports_p2p_native_atomic
            orig_utils_p2p = mods["triton_dist.utils"].supports_p2p_native_atomic
            orig_k15 = mods["triton_dist.kernels.nvidia.common_ops"].barrier_all_intra_node_non_atomic_block
            orig_k11 = mods["triton_dist.kernels.nvidia.common_ops"].barrier_all_intra_node_atomic_cas_block

            with mock.patch.dict(sys.modules, mods), \
                    mock.patch.dict(os.environ, env), \
                    mock.patch.object(harness, "UTILS_SHA256", stub_files["utils.py"][1]), \
                    mock.patch.object(harness, "COMMON_OPS_SHA256", stub_files["common_ops.py"][1]), \
                    contextlib.redirect_stdout(io.StringIO()):
                harness.run(rank, 2, {}, outputs, test["launch"])

            # Verify every in-memory monkeypatch is cleanly restored on exit.
            self.assertIs(
                mods["triton_dist.kernels.nvidia.common_ops"].supports_p2p_native_atomic,
                orig_common_p2p,
            )
            self.assertIs(mods["triton_dist.utils"].supports_p2p_native_atomic, orig_utils_p2p)
            self.assertIs(
                mods["triton_dist.kernels.nvidia.common_ops"].barrier_all_intra_node_non_atomic_block,
                orig_k15,
            )
            self.assertIs(
                mods["triton_dist.kernels.nvidia.common_ops"].barrier_all_intra_node_atomic_cas_block,
                orig_k11,
            )
            self.assertEqual(events[-1], "finalize_distributed")
            return outputs, events

    def test_n_word_oob_repro_triggers_k15_fallback_and_overwrites_bank1_guard_words(self):
        outputs, events = self._run_variant("n_word_oob_repro", rank=1, shadow_parent=True)
        self.assertEqual(outputs["topology"].tolist(), [1, 2, 2, 1, 1, 1])
        self.assertEqual(outputs["dispatch"].tolist(), [1, 2, 2, 2, 6, 1, 0, 2, 0, 3])
        self.assertEqual(outputs["flags_final"].tolist(), [2, 2])
        self.assertEqual(outputs["guard_final"].tolist(), [2, 2, 999003, 999004, 999005, 999006])
        k15_events = [e for e in events if isinstance(e, tuple) and e[0] == "k15_non_atomic"]
        k11_events = [e for e in events if isinstance(e, tuple) and e[0] == "k11_atomic_cas"]
        self.assertEqual(len(k15_events), 2)
        self.assertEqual(len(k11_events), 0)

    def test_two_n_word_control_keeps_all_guard_words_untouched(self):
        outputs, events = self._run_variant("two_n_word_control", rank=0)
        self.assertEqual(outputs["topology"].tolist(), [0, 2, 2, 1, 0, 0])
        self.assertEqual(outputs["dispatch"].tolist(), [0, 2, 2, 4, 6, 1, 0, 2, 0, 3])
        self.assertEqual(outputs["flags_final"].tolist(), [2, 2, 2, 2])
        self.assertEqual(outputs["guard_final"].tolist(), [999001, 999002, 999003, 999004, 999005, 999006])
        k15_events = [e for e in events if isinstance(e, tuple) and e[0] == "k15_non_atomic"]
        self.assertEqual(len(k15_events), 2)

    def test_tampered_pinned_files_and_modules_raise_before_distributed_init(self):
        batch = judge.build_batch_spec()
        launch = batch["tests"][0]["launch"]
        outputs = {
            "topology": _FakeInt32Buffer([judge.INT32_SENTINEL] * 6),
            "dispatch": _FakeInt32Buffer([judge.INT32_SENTINEL] * 10),
            "flags_final": _FakeInt32Buffer([judge.INT32_SENTINEL] * 2),
            "guard_final": _FakeInt32Buffer([judge.INT32_SENTINEL] * 6),
        }
        env = {"WORLD_SIZE": "2", "LOCAL_WORLD_SIZE": "2", "LOCAL_RANK": "0"}
        with tempfile.TemporaryDirectory() as tmp:
            tampered_repo = Path(tmp) / "tampered.py"
            tampered_repo.write_bytes(b"# tampered\n")
            mods, stub_files, _ = _make_fake_runtime(tmp)

            # 1. Tampered T06 common_ops_fallback.py
            with mock.patch.dict(sys.modules, mods), \
                    mock.patch.dict(os.environ, env), \
                    mock.patch.object(harness, "T06_FALLBACK_PATH", tampered_repo):
                with self.assertRaisesRegex(ValueError, "T06 common_ops_fallback.py SHA-256 mismatch"):
                    harness.run(0, 2, {}, outputs, launch)
            mods["triton_dist.utils"].initialize_distributed.assert_not_called()

            # 2. Tampered installed triton_dist/utils.py
            with mock.patch.dict(sys.modules, mods), \
                    mock.patch.dict(os.environ, env), \
                    mock.patch.object(harness, "COMMON_OPS_SHA256", stub_files["common_ops.py"][1]):
                with self.assertRaisesRegex(ValueError, r"installed triton_dist/utils\.py differs"):
                    harness.run(0, 2, {}, outputs, launch)
            mods["triton_dist.utils"].initialize_distributed.assert_not_called()

            # 3. Tampered installed triton_dist/kernels/nvidia/common_ops.py
            with mock.patch.dict(sys.modules, mods), \
                    mock.patch.dict(os.environ, env), \
                    mock.patch.object(harness, "UTILS_SHA256", stub_files["utils.py"][1]):
                with self.assertRaisesRegex(ValueError, r"installed triton_dist/kernels/nvidia/common_ops\.py differs"):
                    harness.run(0, 2, {}, outputs, launch)
            mods["triton_dist.utils"].initialize_distributed.assert_not_called()

    def test_harness_fails_closed_if_fallback_path_is_not_taken(self):
        batch = judge.build_batch_spec()
        launch = batch["tests"][0]["launch"]
        outputs = {
            "topology": _FakeInt32Buffer([judge.INT32_SENTINEL] * 6),
            "dispatch": _FakeInt32Buffer([judge.INT32_SENTINEL] * 10),
            "flags_final": _FakeInt32Buffer([judge.INT32_SENTINEL] * 2),
            "guard_final": _FakeInt32Buffer([judge.INT32_SENTINEL] * 6),
        }
        env = {"WORLD_SIZE": "2", "LOCAL_WORLD_SIZE": "2", "LOCAL_RANK": "0"}
        with tempfile.TemporaryDirectory() as tmp:
            mods, stub_files, _ = _make_fake_runtime(tmp)
            common_ops = mods["triton_dist.kernels.nvidia.common_ops"]
            # Simulate a broken barrier_all_on_stream that ignores supports_p2p_native_atomic and calls K11.
            common_ops.barrier_all_on_stream = lambda ctx, stream=None: (
                common_ops.supports_p2p_native_atomic(),
                common_ops.barrier_all_intra_node_atomic_cas_block[(1,)](
                    ctx.local_rank, ctx.rank, ctx.num_local_ranks, ctx.symm_barrier
                ),
            )
            orig_p2p = common_ops.supports_p2p_native_atomic
            with mock.patch.dict(sys.modules, mods), \
                    mock.patch.dict(os.environ, env), \
                    mock.patch.object(harness, "UTILS_SHA256", stub_files["utils.py"][1]), \
                    mock.patch.object(harness, "COMMON_OPS_SHA256", stub_files["common_ops.py"][1]), \
                    contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(RuntimeError, "expected K15 fallback dispatch"):
                    harness.run(0, 2, {}, outputs, launch)
            # Even after failure, monkeypatches are restored and finalize_distributed ran.
            self.assertIs(common_ops.supports_p2p_native_atomic, orig_p2p)
            mods["triton_dist.utils"].finalize_distributed.assert_called_once_with()

    def test_verify_pinned_module_rejects_non_module_and_missing_file(self):
        with self.assertRaises(TypeError):
            harness.verify_pinned_module(lambda: None, harness.UTILS_SHA256, "triton_dist/utils.py")
        no_file = types.ModuleType("triton_dist.utils")
        with self.assertRaises(ValueError):
            harness.verify_pinned_module(no_file, harness.UTILS_SHA256, "triton_dist/utils.py")


class JudgeVerdictTests(unittest.TestCase):
    def setUp(self):
        self.batch = judge.build_batch_spec()

    def test_oob_reproduced_with_clean_control_passes_and_ties_1709(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = _write_synthetic_bundle(Path(tmp) / "bundle", self.batch)
            report = judge.judge_bundle(HERE, bundle, request_commit="a" * 40)
            self.assertEqual(report["verdict"], "oob_reproduced_with_clean_control")
            self.assertTrue(report["ok"])
            self.assertTrue(report["evidence_1709_observed_failure"])
            self.assertEqual(report["lean_theorem"], "k15_host_n_word_allocation_oob")
            self.assertEqual(report["finding_id"], "F05")
            by_id = {t["id"]: t for t in report["tests"]}
            self.assertEqual(by_id[judge.REPRO_TEST_ID]["observation"], "guard_overwritten_as_modeled")
            self.assertEqual(by_id[judge.REPRO_TEST_ID]["guard_summary"]["records_matching_modeled_bank1_oob"], 20)
            self.assertEqual(by_id[judge.REPRO_TEST_ID]["guard_summary"]["total_changed_guard_words"], 40)
            self.assertEqual(by_id[judge.CONTROL_TEST_ID]["observation"], "pass")
            self.assertEqual(by_id[judge.CONTROL_TEST_ID]["guard_summary"]["total_changed_guard_words"], 0)
            self.assertTrue(by_id[judge.CONTROL_TEST_ID]["repeat_bit_identical"])

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = judge.main([str(bundle), "--request-commit", "a" * 40, "--json"])
            self.assertEqual(rc, 0)
            self.assertEqual(json.loads(buf.getvalue())["verdict"], "oob_reproduced_with_clean_control")

            md = judge.render_markdown(report)
            self.assertIn("oob_reproduced_with_clean_control", md)
            self.assertIn("#1709", md)
            self.assertIn("k15_host_n_word_allocation_oob", md)

    def test_oob_not_reproduced_exits_1(self):
        canaries = harness.guard_canaries(harness.GUARD_WORDS)
        with tempfile.TemporaryDirectory() as tmp:
            bundle = _write_synthetic_bundle(
                Path(tmp) / "bundle",
                self.batch,
                repro_guard_fn=lambda _rep, _rank, _g: list(canaries),
            )
            report = judge.judge_bundle(HERE, bundle)
            self.assertEqual(report["verdict"], "oob_not_reproduced")
            self.assertFalse(report["ok"])
            self.assertFalse(report["evidence_1709_observed_failure"])
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(judge.main([str(bundle)]), 1)

    def test_control_guard_overwrite_is_control_violation(self):
        def _corrupt_control(rep, rank, guard):
            if rep == 3 and rank == 1:
                guard[0] = 2
            return guard

        with tempfile.TemporaryDirectory() as tmp:
            bundle = _write_synthetic_bundle(
                Path(tmp) / "bundle",
                self.batch,
                control_guard_fn=_corrupt_control,
            )
            report = judge.judge_bundle(HERE, bundle)
            self.assertEqual(report["verdict"], "control_violation")
            self.assertEqual(report["error_kind"], "guard_overwritten")
            self.assertFalse(report["ok"])
            self.assertFalse(report["evidence_1709_observed_failure"])

    def test_control_flaky_dispatch_is_control_violation(self):
        # Change orig_supports_p2p_native_atomic (index 5) on one repeat so control is flaky without protocol error.
        disp_override = {(judge.CONTROL_TEST_ID, 4, 0): [0, 2, 2, 4, 6, 0, 0, 2, 0, 3]}
        with tempfile.TemporaryDirectory() as tmp:
            bundle = _write_synthetic_bundle(
                Path(tmp) / "bundle",
                self.batch,
                dispatch_override=disp_override,
            )
            report = judge.judge_bundle(HERE, bundle)
            self.assertEqual(report["verdict"], "control_violation")
            self.assertEqual(report["error_kind"], "flaky")
            self.assertFalse(report["ok"])

    def test_short_repeats_is_inconclusive_and_exits_1(self):
        cases = (
            ("fewer_runs", {"meta_repeats": 5, "len_runs": 5}),
            ("failed_repeat", {"meta_repeats": 10, "len_runs": 10, "fail_repeat": 7}),
        )
        for name, cfg in cases:
            with self.subTest(case=name), tempfile.TemporaryDirectory() as tmp:
                bundle = _write_synthetic_bundle(
                    Path(tmp) / "bundle",
                    self.batch,
                    short_repeats_for={judge.REPRO_TEST_ID: cfg},
                )
                report = judge.judge_bundle(HERE, bundle)
                self.assertEqual(report["verdict"], "inconclusive")
                self.assertEqual(report["error_kind"], "short_repeats")
                self.assertFalse(report["ok"])
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(judge.main([str(bundle)]), 1)

    def test_sentinel_untouched_is_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = _write_synthetic_bundle(
                Path(tmp) / "bundle",
                self.batch,
                repro_guard_fn=lambda rep, rank, g: [judge.INT32_SENTINEL] * 6 if (rep == 0 and rank == 0) else g,
            )
            report = judge.judge_bundle(HERE, bundle)
            self.assertEqual(report["verdict"], "error")
            self.assertEqual(report["error_kind"], "sentinel_untouched")
            self.assertFalse(report["ok"])

    def test_unpatched_or_wrong_dispatch_is_protocol_error(self):
        # patched_supports_p2p_native_atomic=1, non_atomic_calls=0, atomic_cas_calls=2
        bad_disp = {(judge.REPRO_TEST_ID, 0, 0): [0, 2, 2, 2, 6, 1, 1, 0, 2, 1]}
        with tempfile.TemporaryDirectory() as tmp:
            bundle = _write_synthetic_bundle(
                Path(tmp) / "bundle",
                self.batch,
                dispatch_override=bad_disp,
            )
            report = judge.judge_bundle(HERE, bundle)
            self.assertEqual(report["verdict"], "error")
            self.assertEqual(report["error_kind"], "protocol_error")
            self.assertFalse(report["ok"])

    def test_repro_corruption_beyond_2n_is_error(self):
        def _corrupt_past_2n(rep, rank, guard):
            if rep == 0 and rank == 0:
                guard[2] = 777
            return guard

        with tempfile.TemporaryDirectory() as tmp:
            bundle = _write_synthetic_bundle(
                Path(tmp) / "bundle",
                self.batch,
                repro_guard_fn=_corrupt_past_2n,
            )
            report = judge.judge_bundle(HERE, bundle)
            self.assertEqual(report["verdict"], "error")
            self.assertEqual(report["error_kind"], "unexpected_guard_corruption")
            self.assertFalse(report["ok"])

    def test_runtime_error_status_is_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = _write_synthetic_bundle(
                Path(tmp) / "bundle",
                self.batch,
                status_override={judge.REPRO_TEST_ID: "runtime_error"},
            )
            report = judge.judge_bundle(HERE, bundle)
            self.assertEqual(report["verdict"], "error")
            self.assertEqual(report["error_kind"], "runtime_error")
            self.assertFalse(report["ok"])

    def test_dl03_and_bundle_integrity_failures_exit_2(self):
        with tempfile.TemporaryDirectory() as tmp:
            # 1. Missing DONE
            b_nodone = _write_synthetic_bundle(Path(tmp) / "nodone", self.batch, write_done=False)
            with self.assertRaises(judge.BundleError):
                judge.judge_bundle(HERE, b_nodone)
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(judge.main([str(b_nodone)]), 2)

            # 2. Missing DL-03 platform record
            b_noplat = _write_synthetic_bundle(
                Path(tmp) / "noplat",
                self.batch,
                platform_override={judge.REPRO_TEST_ID: None},
            )
            with self.assertRaises(judge.BundleError):
                judge.judge_bundle(HERE, b_noplat)

            # 3. Wrong request commit
            b_commit = _write_synthetic_bundle(Path(tmp) / "commit", self.batch, request_commit="a" * 40)
            with self.assertRaises(judge.BundleError):
                judge.judge_bundle(HERE, b_commit, request_commit="b" * 40)



    def test_supersedes_001_identical_except_timeout_900(self):
        loaded = gpurun_run.load_batch(HERE)
        self.assertEqual(loaded["batch_id"], "t06-fallback-barrier-002")
        self.assertEqual(loaded["supersedes"], "t06-fallback-barrier-001")
        self.assertEqual(loaded["timeout_s"], 1800)
        old = json.loads((HERE.parent / "t06-fallback-barrier-001" / "batch.json").read_text())
        self.assertEqual(loaded["requires"], old["requires"])
        self.assertEqual(len(loaded["tests"]), len(old["tests"]))
        for new_t, old_t in zip(loaded["tests"], old["tests"]):
            self.assertEqual(new_t["timeout_s"], 900)
            self.assertEqual(old_t["timeout_s"], 300)
            self.assertEqual(
                new_t["entry"],
                "experiments/interp_gpu/batches/t06-fallback-barrier-002/harness.py::run",
            )
            new_cmp = {k: v for k, v in new_t.items() if k not in ("entry", "timeout_s")}
            old_cmp = {k: v for k, v in old_t.items() if k not in ("entry", "timeout_s")}
            self.assertEqual(new_cmp, old_cmp)


if __name__ == "__main__":
    unittest.main()
