"""CPU-only unit tests for protocol-1 GPU batch `t06-ring-nontma-002` (supersedes `t06-ring-nontma-001` for Issue #2533; original Issue #2495)."""
from contextlib import redirect_stdout
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
SCRIPTS = ROOT / "scripts"
for _p in (str(HERE), str(SCRIPTS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from gpurun import run as gpurun_run  # noqa: E402
from interp import tensorfile  # noqa: E402
from interp.tensorfile import Tensor  # noqa: E402
import harness  # noqa: E402
import judge  # noqa: E402

SAMPLE_COMMIT = "a" * 40


def _sample_env():
    return {
        "nodes": 1,
        "python": "3.11.9",
        "cuda": "12.6",
        "driver": "550.90.07",
        "gpus": [
            {"name": "NVIDIA H800 80GB HBM3", "sm": 90, "memory_mib": 81559},
            {"name": "NVIDIA H800 80GB HBM3", "sm": 90, "memory_mib": 81559},
        ],
        "versions": {
            "torch": "2.6.0+cu126",
            "triton": "3.2.0",
            "triton_dist": "0.1.0+git7908e4ea",
            "nvshmem_library": "3.6.5",
            "nvshmem_bindings": "0.1.0",
        },
        "envs": ["triton-dist"],
    }


def _sample_platform(repeats=10, a8_ok=True):
    rank0_tr = {"names": ["P2P"], "bitmap": 1, "reach": [[7], [7]]}
    rank1_tr = {"names": ["P2P"], "bitmap": 1, "reach": [[7], [7]]}
    return {
        "devices": [0, 1],
        "cudaDevP2PAttrNativeAtomicSupported": {"0->1": a8_ok, "1->0": True},
        "nvlink": {"0->1": 18, "1->0": 18},
        "nvshmem_transport": [[rank0_tr, rank1_tr] for _ in range(repeats)],
    }


def _write_tensor(test_dir, key, tensor):
    digest = tensor.sha256()
    path = test_dir / "out" / key / f"{digest}.tensor"
    path.parent.mkdir(parents=True, exist_ok=True)
    tensorfile.write(path, tensor)
    return digest


def _write_synthetic_bundle(
    bundle_dir,
    batch,
    expected_by_test,
    *,
    request_commit=SAMPLE_COMMIT,
    done=True,
    overrides=None,
):
    """Build a synthetic complete protocol-1 dist result bundle for offline judge tests."""
    overrides = overrides or {}
    bundle_dir = Path(bundle_dir)
    bundle_dir.mkdir(parents=True, exist_ok=True)
    (bundle_dir / "env.json").write_text(json.dumps(_sample_env(), indent=2) + "\n")

    manifest_tests = {}
    for test in batch["tests"]:
        tid = test["id"]
        ov = overrides.get(tid, {})
        status = ov.get("status", "ok")
        manifest_tests[tid] = status
        tdir = bundle_dir / tid
        tdir.mkdir(parents=True, exist_ok=True)

        if status != "ok":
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
                "runs": [{"status": status, "exit_code": 1, "rank_status": [status, status], "outputs": {}}],
                "distinct": {},
                "platform": ov.get("platform", _sample_platform(repeats=1)),
            }
            if status == "timeout":
                meta["platform"] = ov.get("platform", _sample_platform(repeats=1))
            (tdir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
            continue

        repeats_meta = ov.get("repeats_meta", test["repeats"])
        num_runs = ov.get("num_runs", test["repeats"])
        runs = []
        distinct = {}
        for rep_idx in range(num_runs):
            outs = {}
            for rank in range(test["ranks"]):
                for spec in test["outputs"]:
                    name = spec["name"]
                    key = f"rank{rank}/{name}"
                    tensor = expected_by_test[tid][rank][name]
                    mutator = ov.get("mutate_tensor")
                    if mutator is not None:
                        tensor = mutator(rep_idx, rank, name, tensor)
                    digest = _write_tensor(tdir, key, tensor)
                    outs[key] = digest
                    distinct.setdefault(key, {})
                    distinct[key][digest] = distinct[key].get(digest, 0) + 1
            runs.append({
                "status": "ok",
                "exit_code": 0,
                "rank_status": ["ok"] * test["ranks"],
                "outputs": outs,
            })

        meta = {
            "status": "ok",
            "ranks": test["ranks"],
            "launcher": test["launcher"],
            "repeats": repeats_meta,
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
        }
        if ov.get("omit_platform"):
            pass
        else:
            meta["platform"] = ov.get(
                "platform",
                _sample_platform(
                    repeats=ov.get("platform_repeats", test["repeats"]),
                    a8_ok=ov.get("a8_ok", True),
                ),
            )
        (tdir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")

    manifest = {
        "batch_id": batch["batch_id"],
        "protocol": batch["protocol"],
        "mode": batch["mode"],
        "request_commit": request_commit,
        "env_mismatch": [],
        "limits_exceeded": [],
        "tests": manifest_tests,
    }
    (bundle_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    if done:
        (bundle_dir / "DONE").write_text("")
    return bundle_dir


class _FakeTensor:
    """Minimal pure-Python stand-in for a contiguous GPU tensor used by mocked harness tests."""

    def __init__(self, shape, dtype="bf16", data=None, base_ptr=0x100000, offset_elems=0):
        self.shape = tuple(shape)
        self.dtype = dtype
        self.device = "cuda:0"
        self._elem_size = 2 if dtype == "bf16" else (4 if dtype == "int32" else 1)
        self._base_ptr = base_ptr
        self._offset_elems = offset_elems
        n = 1
        for d in self.shape:
            n *= d
        if data is None:
            self._buf = [0] * n
        else:
            self._buf = data

    def element_size(self):
        return self._elem_size

    def is_contiguous(self):
        return True

    def data_ptr(self):
        return self._base_ptr + self._offset_elems * self._elem_size

    def contiguous(self):
        return self

    def to(self, dtype):
        return _FakeTensor(self.shape, dtype=dtype, data=list(self._buf), base_ptr=self._base_ptr)

    def view(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], tuple):
            shape = shape[0]
        return _FakeTensor(
            shape,
            dtype=self.dtype,
            data=self._buf,
            base_ptr=self._base_ptr,
            offset_elems=self._offset_elems,
        )

    def reshape(self, *shape):
        if shape == (-1,):
            n = 1
            for d in self.shape:
                n *= d
            shape = (n,)
        return self.view(*shape)

    def fill_(self, val):
        for i in range(len(self._buf)):
            self._buf[i] = val
        return self

    def copy_(self, other):
        if len(other._buf) != len(self._buf):
            raise ValueError(f"size mismatch in copy_: {len(self._buf)} != {len(other._buf)}")
        for i, v in enumerate(other._buf):
            self._buf[i] = v
        return self

    def repeat(self, reps_r, reps_c):
        rows, cols = self.shape
        out = []
        for _ in range(reps_r):
            for r in range(rows):
                row = self._buf[r * cols:(r + 1) * cols]
                out.extend(row * reps_c)
        return _FakeTensor((rows * reps_r, cols * reps_c), dtype=self.dtype, data=out)

    def __getitem__(self, item):
        if isinstance(item, int) and len(self.shape) == 3:
            _, r, c = self.shape
            start = item * r * c
            return _FakeTensor(
                (r, c),
                dtype=self.dtype,
                data=self._buf[start:start + r * c],
                base_ptr=self._base_ptr,
                offset_elems=self._offset_elems + start,
            )
        if isinstance(item, slice) and len(self.shape) == 1:
            start, stop, step = item.indices(self.shape[0])
            assert step == 1
            return _FakeSlice(self, start, stop)
        if isinstance(item, tuple) and len(item) == 2 and len(self.shape) == 2:
            r_sl, c_sl = item
            rows, cols = self.shape
            r_start, r_stop, _ = r_sl.indices(rows)
            assert c_sl == slice(None)
            return _FakeTensor(
                (r_stop - r_start, cols),
                dtype=self.dtype,
                data=self._buf[r_start * cols:r_stop * cols],
            )
        if isinstance(item, tuple) and item == (slice(None), None) and len(self.shape) == 1:
            return _FakeTensor((self.shape[0], 1), dtype=self.dtype, data=list(self._buf))
        raise NotImplementedError(f"unsupported slice {item!r} on shape {self.shape}")

    def __add__(self, other):
        if len(self.shape) == 2 and len(other.shape) == 2 and other.shape[1] == 1:
            rows, cols = self.shape
            out = [self._buf[r * cols + c] + other._buf[r] for r in range(rows) for c in range(cols)]
            return _FakeTensor((rows, cols), dtype=self.dtype, data=out)
        if isinstance(other, int):
            return _FakeTensor(self.shape, dtype=self.dtype, data=[v + other for v in self._buf])
        raise NotImplementedError

    def __sub__(self, other):
        if isinstance(other, int):
            return _FakeTensor(self.shape, dtype=self.dtype, data=[v - other for v in self._buf])
        raise NotImplementedError

    def __mul__(self, other):
        if isinstance(other, int):
            return _FakeTensor(self.shape, dtype=self.dtype, data=[v * other for v in self._buf])
        raise NotImplementedError

    def __mod__(self, other):
        if isinstance(other, int):
            return _FakeTensor(self.shape, dtype=self.dtype, data=[v % other for v in self._buf])
        raise NotImplementedError


class _FakeSlice:
    """View into a contiguous slice of a 1D `_FakeTensor` backing buffer."""

    def __init__(self, parent, start, stop):
        self._parent = parent
        self._start = start
        self._stop = stop
        self.shape = (stop - start,)
        self.dtype = parent.dtype

    @property
    def _buf(self):
        return self._parent._buf[self._start:self._stop]

    def is_contiguous(self):
        return True

    def data_ptr(self):
        return self._parent.data_ptr() + self._start * self._parent.element_size()

    def copy_(self, other):
        vals = other._buf
        assert len(vals) == self._stop - self._start
        self._parent._buf[self._start:self._stop] = list(vals)
        return self

    def fill_(self, val):
        self._parent._buf[self._start:self._stop] = [val] * (self._stop - self._start)
        return self

    def view(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], tuple):
            shape = shape[0]
        return _FakeView(self._parent, self._start, self._stop, shape)


class _FakeView(_FakeSlice):
    def __init__(self, parent, start, stop, shape):
        super().__init__(parent, start, stop)
        self.shape = tuple(shape)


class _FakeStream:
    def __init__(self):
        self.waits = []

    def wait_stream(self, other):
        self.waits.append(other)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class T06RingNonTmaBatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.batch = gpurun_run.load_batch(HERE)
        cls.expected = {t["id"]: judge.expected_outputs(t) for t in cls.batch["tests"]}

    def test_batch_manifest_matches_builder_and_issue_requirements(self):
        rebuilt = judge.build_batch_spec()
        on_disk = json.loads((HERE / "batch.json").read_text())
        self.assertEqual(on_disk, rebuilt)
        self.assertEqual(self.batch["batch_id"], "t06-ring-nontma-002")
        self.assertEqual(self.batch["mode"], "dist")
        self.assertEqual(self.batch["supersedes"], "t06-ring-nontma-001")
        self.assertEqual(
            self.batch["requires"],
            {"sm": 90, "gpus": 2, "nodes": 1, "env": "triton-dist"},
        )
        self.assertTrue(any("Exclusive pair: no" in note for note in self.batch["notes"]))
        self.assertTrue(any("Predicted outcome" in note for note in self.batch["notes"]))

        readme_text = (HERE / "README.md").read_text()
        self.assertIn("Exclusive pair: no, no timing", readme_text)
        self.assertIn("TargetLedger.md", readme_text)
        self.assertIn("## Pre-Run Predictions", readme_text)
        self.assertIn("`t06_ring_nontma/normal`:** **`pass`**", readme_text)
        self.assertIn("`t06_ring_nontma/boundary`:** **`pass`**", readme_text)

        by_id = {t["id"]: t for t in self.batch["tests"]}
        self.assertEqual(set(by_id), {"t06_ring_nontma/normal", "t06_ring_nontma/boundary"})
        for tid, test in by_id.items():
            self.assertEqual(test["ranks"], 2, tid)
            self.assertEqual(test["launcher"], "triton-dist", tid)
            self.assertEqual(test["repeats"], 10, tid)
            self.assertEqual(test["ledger_rows"], ["K14"], tid)
            self.assertEqual(test["launch"]["num_sms"], 16, tid)
            self.assertEqual(test["launch"]["block_size"], 32768, tid)
            self.assertGreaterEqual(test["launch"]["guard_elems"], 32768, tid)
            out_names = [o["name"] for o in test["outputs"]]
            self.assertEqual(out_names, ["topology", "output", "guard"], tid)

        normal_epr = (by_id["t06_ring_nontma/normal"]["launch"]["M"] // 2) * by_id["t06_ring_nontma/normal"]["launch"]["N"]
        boundary_epr = (by_id["t06_ring_nontma/boundary"]["launch"]["M"] // 2) * by_id["t06_ring_nontma/boundary"]["launch"]["N"]
        self.assertEqual(normal_epr % 32768, 0)
        self.assertGreater(normal_epr // 32768, 16)
        self.assertNotEqual(boundary_epr % 32768, 0)
        self.assertGreater((boundary_epr + 32767) // 32768, 16)

    def test_pinned_repo_sources_match_sha256_and_reject_tamper(self):
        harness.verify_pinned_file(harness.T06_FIXED_PATH, harness.T06_FIXED_SHA256, "T06 fixed")
        harness.verify_pinned_file(harness.T06_RS_FINAL_PATH, harness.T06_RS_FINAL_SHA256, "T06 rs final")

        with tempfile.TemporaryDirectory() as tmp:
            tampered = Path(tmp) / "tampered.py"
            tampered.write_bytes(b"# tampered\n")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                harness.verify_pinned_file(tampered, harness.T06_FIXED_SHA256, "T06 fixed")
            fake_mod = types.ModuleType("triton_dist.utils")
            fake_mod.__file__ = str(tampered)
            with self.assertRaisesRegex(ValueError, "differs from Triton-distributed 7908e4ea"):
                harness.verify_pinned_module(fake_mod, harness.TD_UTILS_SHA256, "triton_dist/utils.py")

    def test_harness_rejects_tampered_installed_modules_before_init(self):
        env = {"WORLD_SIZE": "2", "LOCAL_WORLD_SIZE": "2", "LOCAL_RANK": "0"}
        launch = self.batch["tests"][0]["launch"]
        for target_mod in (
            "triton_dist.utils",
            "triton_dist.kernels.nvidia.common_ops",
            "triton_dist.kernels.nvidia.reduce_scatter",
        ):
            with self.subTest(tampered=target_mod), tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                files = {
                    "triton_dist.utils": (tmp_path / "utils.py", harness.TD_UTILS_SHA256),
                    "triton_dist.kernels.nvidia.common_ops": (tmp_path / "common_ops.py", harness.TD_COMMON_OPS_SHA256),
                    "triton_dist.kernels.nvidia.reduce_scatter": (tmp_path / "reduce_scatter.py", harness.TD_REDUCE_SCATTER_SHA256),
                }
                mods = {"torch": mock.MagicMock()}
                for mod_name, (fpath, _) in files.items():
                    fpath.write_bytes(b"# tampered\n" if mod_name == target_mod else b"# stub\n")
                    m = types.ModuleType(mod_name)
                    m.__file__ = str(fpath)
                    mods[mod_name] = m
                mods["triton_dist.utils"].initialize_distributed = mock.Mock(
                    side_effect=AssertionError("entered initialize_distributed despite tampered module")
                )

                # Patch expected SHA-256 of non-target stubs to match their stub bytes so only target_mod fails.
                stub_sha = sha256(b"# stub\n").hexdigest()
                patches = {
                    "TD_UTILS_SHA256": harness.TD_UTILS_SHA256 if target_mod == "triton_dist.utils" else stub_sha,
                    "TD_COMMON_OPS_SHA256": (
                        harness.TD_COMMON_OPS_SHA256
                        if target_mod == "triton_dist.kernels.nvidia.common_ops"
                        else stub_sha
                    ),
                    "TD_REDUCE_SCATTER_SHA256": (
                        harness.TD_REDUCE_SCATTER_SHA256
                        if target_mod == "triton_dist.kernels.nvidia.reduce_scatter"
                        else stub_sha
                    ),
                }
                with mock.patch.dict(sys.modules, mods), \
                        mock.patch.dict(os.environ, env), \
                        mock.patch.multiple(harness, **patches):
                    with self.assertRaisesRegex(ValueError, "differs from Triton-distributed 7908e4ea"):
                        harness.run(0, 2, {}, {}, launch)
                mods["triton_dist.utils"].initialize_distributed.assert_not_called()

    def test_harness_run_calls_ring_reduce_non_tma_directly_with_adjacent_guard(self):
        """Mocked end-to-end harness execution verifies direct K14 call, guard adjacency, and cleanup."""
        env = {"WORLD_SIZE": "2", "LOCAL_WORLD_SIZE": "2", "LOCAL_RANK": "0"}
        # Use a compact valid boundary launch geometry with exact K14_BLOCK_SIZE for fast mocked execution.
        m, n = 4, 16385  # M_per_rank=2, elems_per_rank=32770 = 1*32768 + 2 (masked tail!)
        launch = {
            "row": "K14",
            "tutorial": "06",
            "case": "boundary",
            "M": m,
            "N": n,
            "band_rows": 2,
            "num_sms": 16,
            "block_size": 32768,
            "guard_elems": 32768,
        }
        cur_stream = _FakeStream()
        red_stream = _FakeStream()
        recorded = {"ring_reduce_non_tma_calls": [], "ring_reduce_called": False, "finalized": []}

        class _FakeCuda:
            @staticmethod
            def current_device():
                return 0

            @staticmethod
            def current_stream():
                return cur_stream

            @staticmethod
            def stream(s):
                return s

            @staticmethod
            def synchronize():
                pass

        fake_torch = types.SimpleNamespace(
            bfloat16="bf16",
            int32="int32",
            cuda=_FakeCuda,
            tensor=lambda vals, dtype="int32", device="cuda:0": _FakeTensor((len(vals),), dtype=dtype, data=list(vals)),
            empty=lambda shape, dtype="bf16", device="cuda:0": _FakeTensor(shape, dtype=dtype),
            arange=lambda count, dtype="int32", device="cuda:0": _FakeTensor((count,), dtype=dtype, data=list(range(count))),
            div=lambda a, b, rounding_mode="floor": _FakeTensor(a.shape, dtype=a.dtype, data=[v // b for v in a._buf]),
        )

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            stub_bytes = b"# verified stub\n"
            stub_sha = sha256(stub_bytes).hexdigest()
            utils_file = tmp_path / "utils.py"
            common_file = tmp_path / "common_ops.py"
            rs_file = tmp_path / "reduce_scatter.py"
            for f in (utils_file, common_file, rs_file):
                f.write_bytes(stub_bytes)

            td_utils = types.ModuleType("triton_dist.utils")
            td_utils.__file__ = str(utils_file)
            td_utils.initialize_distributed = lambda: types.SimpleNamespace(rank=lambda: 0, size=lambda: 2)
            td_utils.finalize_distributed = lambda: recorded["finalized"].append("dist")
            td_utils.nvshmem_barrier_all_on_stream = lambda s: None

            td_common = types.ModuleType("triton_dist.kernels.nvidia.common_ops")
            td_common.__file__ = str(common_file)
            td_common.barrier_all_on_stream = lambda b, s: None

            td_rs = types.ModuleType("triton_dist.kernels.nvidia.reduce_scatter")
            td_rs.__file__ = str(rs_file)
            td_rs.has_tma = lambda: True

            def _forbidden_ring_reduce(*args, **kwargs):
                recorded["ring_reduce_called"] = True
                raise AssertionError("ring_reduce must not be called; must call ring_reduce_non_tma directly")

            def _mock_ring_reduce_non_tma(inp, out, begin_idx, num_splits, num_sms=16):
                recorded["ring_reduce_non_tma_calls"].append(
                    (tuple(inp.shape), tuple(out.shape), begin_idx, num_splits, num_sms)
                )
                out.fill_(42.0)
                return out

            td_rs.ring_reduce = _forbidden_ring_reduce
            td_rs.ring_reduce_non_tma = _mock_ring_reduce_non_tma

            fake_barrier = types.SimpleNamespace(finalize=lambda: recorded["finalized"].append("barrier"))
            fake_ctx = types.SimpleNamespace(
                local_rank=0,
                local_world_size=2,
                overlap_with_gemm=False,
                reduction_stream=red_stream,
                barrier=fake_barrier,
                get_scatter_bufs_and_signal_for_each_node=lambda x, nid: ([x, x], None),
                reset_barriers=lambda: recorded["finalized"].append("reset"),
                finalize=lambda: recorded["finalized"].append("ctx"),
            )
            fake_t06 = types.SimpleNamespace(
                barrier_all_on_stream=td_common.barrier_all_on_stream,
                ring_reduce=td_rs.ring_reduce,
                create_reduce_scater_2d_ctx=lambda *a, **kw: fake_ctx,
                intra_node_scatter=lambda *a, **kw: None,
            )

            inputs = {"x_band": _FakeTensor((2, 2, n), dtype="int8", data=[1] * (2 * 2 * n))}
            outputs = {
                "topology": _FakeTensor((6,), dtype="int32"),
                "output": _FakeTensor((2, n), dtype="bf16", data=[0x7FCD] * (2 * n)),
                "guard": _FakeTensor((32768,), dtype="bf16", data=[0x7FCD] * 32768),
            }
            mods = {
                "torch": fake_torch,
                "triton_dist.utils": td_utils,
                "triton_dist.kernels.nvidia.common_ops": td_common,
                "triton_dist.kernels.nvidia.reduce_scatter": td_rs,
            }
            with mock.patch.dict(sys.modules, mods), \
                    mock.patch.dict(os.environ, env), \
                    mock.patch.multiple(
                        harness,
                        TD_UTILS_SHA256=stub_sha,
                        TD_COMMON_OPS_SHA256=stub_sha,
                        TD_REDUCE_SCATTER_SHA256=stub_sha,
                    ), \
                    mock.patch.object(harness, "load_pinned_module", return_value=fake_t06), \
                    redirect_stdout(io.StringIO()):
                harness.run(0, 2, inputs, outputs, launch)

        self.assertFalse(recorded["ring_reduce_called"])
        self.assertEqual(recorded["ring_reduce_non_tma_calls"], [((4, n), (2, n), 0, 2, 16)])
        self.assertEqual(outputs["topology"]._buf, [0, 2, 2, 1, 0, 0])
        self.assertTrue(all(v == 42.0 for v in outputs["output"]._buf))
        self.assertTrue(all(v == harness.GUARD_CANARY_BF16 for v in outputs["guard"]._buf))
        self.assertEqual(recorded["finalized"], ["reset", "ctx", "barrier", "dist"])

    def test_judge_passes_on_clean_10_repeat_bundle(self):
        with tempfile.TemporaryDirectory() as tmp:
            bdir = _write_synthetic_bundle(Path(tmp) / "bundle", self.batch, self.expected)
            report = judge.judge_bundle(HERE, bdir, request_commit=SAMPLE_COMMIT)
            self.assertTrue(report["passed"])
            self.assertEqual(len(report["tests"]), 2)
            for entry in report["tests"]:
                self.assertEqual(entry["verdict"], "pass")
                self.assertEqual(entry["classes"], [])
                self.assertEqual(entry["repeats_observed"], 10)
                for rank in (0, 1):
                    self.assertEqual(entry["guard_observations"][f"rank{rank}/guard"]["observation"], "unchanged")
                    self.assertEqual(entry["guard_observations"][f"rank{rank}/guard"]["changed_elements"], 0)
                    self.assertTrue(entry["outputs"][f"rank{rank}/output"]["repeat_bit_identical"])

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = judge.main([str(bdir), "--batch", str(HERE), "--request-commit", SAMPLE_COMMIT])
            self.assertEqual(rc, 0)
            self.assertIn("t06_ring_nontma/normal", buf.getvalue())
            self.assertIn("t06_ring_nontma/boundary", buf.getvalue())

    def test_judge_rejects_guard_overwritten_with_explicit_class(self):
        for bad_idx in (0, 17905, 32767):
            with self.subTest(bad_idx=bad_idx), tempfile.TemporaryDirectory() as tmp:
                def _clobber_guard(rep_idx, rank, name, tensor, idx=bad_idx):
                    if rank == 1 and name == "guard":
                        raw = bytearray(tensor.data)
                        raw[idx * 2:(idx + 1) * 2] = b"\x00\x00"  # 0.0 overwrites 992.0
                        return Tensor(tensor.dtype, tensor.shape, bytes(raw))
                    return tensor

                bdir = _write_synthetic_bundle(
                    Path(tmp) / "bundle",
                    self.batch,
                    self.expected,
                    overrides={"t06_ring_nontma/boundary": {"mutate_tensor": _clobber_guard}},
                )
                report = judge.judge_bundle(HERE, bdir, request_commit=SAMPLE_COMMIT)
                self.assertFalse(report["passed"])
                by_id = {e["id"]: e for e in report["tests"]}
                self.assertEqual(by_id["t06_ring_nontma/normal"]["verdict"], "pass")
                b_entry = by_id["t06_ring_nontma/boundary"]
                self.assertEqual(b_entry["verdict"], "mismatch")
                self.assertIn("guard_overwritten", b_entry["classes"])
                obs = b_entry["guard_observations"]["rank1/guard"]
                self.assertEqual(obs["observation"], "overwritten")
                self.assertEqual(obs["changed_elements"], 1)
                self.assertEqual(obs["first_changed_index"], bad_idx)

                with redirect_stdout(io.StringIO()):
                    rc = judge.main([str(bdir), "--batch", str(HERE), "--request-commit", SAMPLE_COMMIT])
                self.assertEqual(rc, 1)

    def test_judge_rejects_bf16_output_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            def _corrupt_output(rep_idx, rank, name, tensor):
                if rank == 0 and name == "output":
                    raw = bytearray(tensor.data)
                    # Flip a byte in the last element (inside the masked boundary block).
                    raw[-2:] = judge.bf16_bytes_exact(250)
                    return Tensor(tensor.dtype, tensor.shape, bytes(raw))
                return tensor

            bdir = _write_synthetic_bundle(
                Path(tmp) / "bundle",
                self.batch,
                self.expected,
                overrides={"t06_ring_nontma/boundary": {"mutate_tensor": _corrupt_output}},
            )
            report = judge.judge_bundle(HERE, bdir, request_commit=SAMPLE_COMMIT)
            self.assertFalse(report["passed"])
            b_entry = next(e for e in report["tests"] if e["id"] == "t06_ring_nontma/boundary")
            self.assertEqual(b_entry["verdict"], "mismatch")
            self.assertIn("value_mismatch", b_entry["classes"])

    def test_judge_rejects_unfilled_sentinel_in_output_and_guard(self):
        for target in ("full_output", "partial_output", "guard"):
            with self.subTest(target=target), tempfile.TemporaryDirectory() as tmp:
                def _inject_sentinel(rep_idx, rank, name, tensor, mode=target):
                    if rank == 0 and mode == "full_output" and name == "output":
                        return tensorfile.filled(tensor.dtype, tensor.shape, judge.OUTPUT_SENTINEL_HEX)
                    if rank == 0 and mode == "partial_output" and name == "output":
                        raw = bytearray(tensor.data)
                        raw[0:2] = judge.OUTPUT_SENTINEL_BYTES
                        return Tensor(tensor.dtype, tensor.shape, bytes(raw))
                    if rank == 0 and mode == "guard" and name == "guard":
                        return tensorfile.filled(tensor.dtype, tensor.shape, judge.OUTPUT_SENTINEL_HEX)
                    return tensor

                bdir = _write_synthetic_bundle(
                    Path(tmp) / "bundle",
                    self.batch,
                    self.expected,
                    overrides={"t06_ring_nontma/normal": {"mutate_tensor": _inject_sentinel}},
                )
                report = judge.judge_bundle(HERE, bdir, request_commit=SAMPLE_COMMIT)
                self.assertFalse(report["passed"])
                n_entry = next(e for e in report["tests"] if e["id"] == "t06_ring_nontma/normal")
                self.assertEqual(n_entry["verdict"], "mismatch")
                self.assertIn("sentinel", n_entry["classes"])

    def test_judge_rejects_short_repeats_and_flaky_repeats(self):
        with tempfile.TemporaryDirectory() as tmp:
            bdir = _write_synthetic_bundle(
                Path(tmp) / "short",
                self.batch,
                self.expected,
                overrides={"t06_ring_nontma/normal": {"repeats_meta": 5, "num_runs": 5}},
            )
            report = judge.judge_bundle(HERE, bdir, request_commit=SAMPLE_COMMIT)
            self.assertFalse(report["passed"])
            n_entry = next(e for e in report["tests"] if e["id"] == "t06_ring_nontma/normal")
            self.assertEqual(n_entry["verdict"], "mismatch")
            self.assertIn("short_repeats", n_entry["classes"])
            self.assertEqual(n_entry["repeats_observed"], 5)

        with tempfile.TemporaryDirectory() as tmp:
            def _flaky_on_last_repeat(rep_idx, rank, name, tensor):
                if rep_idx == 9 and rank == 1 and name == "output":
                    raw = bytearray(tensor.data)
                    raw[0:2] = judge.bf16_bytes_exact(250)
                    return Tensor(tensor.dtype, tensor.shape, bytes(raw))
                return tensor

            bdir = _write_synthetic_bundle(
                Path(tmp) / "flaky",
                self.batch,
                self.expected,
                overrides={"t06_ring_nontma/normal": {"mutate_tensor": _flaky_on_last_repeat}},
            )
            report = judge.judge_bundle(HERE, bdir, request_commit=SAMPLE_COMMIT)
            self.assertFalse(report["passed"])
            n_entry = next(e for e in report["tests"] if e["id"] == "t06_ring_nontma/normal")
            self.assertEqual(n_entry["verdict"], "mismatch")
            self.assertIn("flaky", n_entry["classes"])
            self.assertIn("value_mismatch", n_entry["classes"])

    def test_judge_enforces_dl03_platform_and_a8_checks(self):
        # Missing platform record -> BundleError (exit code 2).
        with tempfile.TemporaryDirectory() as tmp:
            bdir = _write_synthetic_bundle(
                Path(tmp) / "no_plat",
                self.batch,
                self.expected,
                overrides={"t06_ring_nontma/normal": {"omit_platform": True}},
            )
            with self.assertRaises(judge.BundleError):
                judge.judge_bundle(HERE, bdir, request_commit=SAMPLE_COMMIT)

        # Truncated nvshmem_transport repeats -> BundleError (exit code 2).
        with tempfile.TemporaryDirectory() as tmp:
            bdir = _write_synthetic_bundle(
                Path(tmp) / "short_plat",
                self.batch,
                self.expected,
                overrides={"t06_ring_nontma/normal": {"platform_repeats": 4}},
            )
            with self.assertRaises(judge.BundleError):
                judge.judge_bundle(HERE, bdir, request_commit=SAMPLE_COMMIT)

        # A8 native P2P atomic false on 0->1 -> verdict mismatch with platform_a8 (exit code 1).
        with tempfile.TemporaryDirectory() as tmp:
            bdir = _write_synthetic_bundle(
                Path(tmp) / "bad_a8",
                self.batch,
                self.expected,
                overrides={"t06_ring_nontma/boundary": {"a8_ok": False}},
            )
            report = judge.judge_bundle(HERE, bdir, request_commit=SAMPLE_COMMIT)
            self.assertFalse(report["passed"])
            b_entry = next(e for e in report["tests"] if e["id"] == "t06_ring_nontma/boundary")
            self.assertEqual(b_entry["verdict"], "mismatch")
            self.assertIn("platform_a8", b_entry["classes"])

        # Missing DONE marker or request_commit mismatch -> BundleError (exit code 2).
        with tempfile.TemporaryDirectory() as tmp:
            bdir = _write_synthetic_bundle(Path(tmp) / "no_done", self.batch, self.expected, done=False)
            with self.assertRaisesRegex(judge.BundleError, "DONE"):
                judge.judge_bundle(HERE, bdir, request_commit=SAMPLE_COMMIT)
        with tempfile.TemporaryDirectory() as tmp:
            bdir = _write_synthetic_bundle(Path(tmp) / "bad_commit", self.batch, self.expected)
            with self.assertRaisesRegex(judge.BundleError, "request_commit"):
                judge.judge_bundle(HERE, bdir, request_commit="b" * 40)

    def test_expected_outputs_match_independent_hand_computed_values(self):
        """Independently verify exact BF16 outputs without calling judge.expected_outputs' formula."""
        # Hand-computed from pinned x_band int8 inputs + shift ((band_idx * 3 + rank * 5) % 15) - 7:
        #   normal (M=576, N=2048, M_per_rank=288):
        #     rank 0 [0, 0]     (global_row=0,   band=0): (-81 + -7) + (-11 + -2) = -101 -> 0xc2ca
        #     rank 0 [32, 7]    (global_row=32,  band=1): (-41 + -4) + (-59 +  1) = -103 -> 0xc2ce
        #     rank 1 [0, 0]     (global_row=288, band=9): (-81 +  5) + (-11 + -5) =  -92 -> 0xc2b8
        #     rank 1 [287,2047] (global_row=575, band=17): (11 + -1) + (-56 +  4) =  -42 -> 0xc228
        #   boundary (M=526, N=2050, M_per_rank=263):
        #     rank 0 [0, 0]     (global_row=0,   band=0): (  0 + -7) + ( 76 + -2) =   67 -> 0x4286
        #     rank 0 [32, 7]    (global_row=32,  band=1): (-44 + -4) + (-77 +  1) = -124 -> 0xc2f8
        #     rank 1 [0, 0]     (global_row=263, band=8): (-67 +  2) + (-54 +  7) = -112 -> 0xc2e0
        #     rank 1 [262,2049] (global_row=525, band=16): (-75 + -4) + (-26 +  1) = -104 -> 0xc2d0
        expected_samples = {
            "t06_ring_nontma/normal": [
                (0, 0, 0, 2048, 0xC2CA),
                (0, 32, 7, 2048, 0xC2CE),
                (1, 0, 0, 2048, 0xC2B8),
                (1, 287, 2047, 2048, 0xC228),
            ],
            "t06_ring_nontma/boundary": [
                (0, 0, 0, 2050, 0x4286),
                (0, 32, 7, 2050, 0xC2F8),
                (1, 0, 0, 2050, 0xC2E0),
                (1, 262, 2049, 2050, 0xC2D0),
            ],
        }
        for tid, points in expected_samples.items():
            for dest_rank, row, col, n_cols, want_u16 in points:
                out_tensor = self.expected[tid][dest_rank]["output"]
                idx = row * n_cols + col
                got_u16 = int.from_bytes(out_tensor.data[2 * idx : 2 * idx + 2], "little")
                self.assertEqual(
                    got_u16,
                    want_u16,
                    f"{tid} rank={dest_rank} [{row},{col}]: got 0x{got_u16:04x}, want 0x{want_u16:04x}",
                )



    def test_supersedes_001_identical_except_timeout_900(self):
        loaded = gpurun_run.load_batch(HERE)
        self.assertEqual(loaded["batch_id"], "t06-ring-nontma-002")
        self.assertEqual(loaded["supersedes"], "t06-ring-nontma-001")
        self.assertEqual(loaded["timeout_s"], 1800)
        old = json.loads((HERE.parent / "t06-ring-nontma-001" / "batch.json").read_text())
        self.assertEqual(loaded["requires"], old["requires"])
        self.assertEqual(len(loaded["tests"]), len(old["tests"]))
        for new_t, old_t in zip(loaded["tests"], old["tests"]):
            self.assertEqual(new_t["timeout_s"], 900)
            self.assertEqual(old_t["timeout_s"], 300)
            self.assertEqual(
                new_t["entry"],
                "experiments/interp_gpu/batches/t06-ring-nontma-002/harness.py::run",
            )
            new_cmp = {k: v for k, v in new_t.items() if k not in ("entry", "timeout_s")}
            old_cmp = {k: v for k, v in old_t.items() if k not in ("entry", "timeout_s")}
            self.assertEqual(new_cmp, old_cmp)


if __name__ == "__main__":
    unittest.main()
