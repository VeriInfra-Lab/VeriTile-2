"""CPU-only unit tests for GPU batch `moe-a2a-inter-node-001` (Issue #2497)."""
import contextlib
from hashlib import sha256
import importlib
import importlib.util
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
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


harness = _load("moe_a2a_inter_node_001_harness", HERE / "harness.py")
judge = _load("moe_a2a_inter_node_001_judge", HERE / "judge.py")

from gpurun import run as gpurun_run  # noqa: E402
from interp import gen_inputs, tensorfile  # noqa: E402


class _FakeTensor:
    """Minimal CPU tensor stand-in supporting the torch ops used by `harness.py`."""

    def __init__(self, data, dtype="int32", shape=None, device="cuda:0"):
        self.dtype = dtype
        self.device = device
        if shape is not None:
            self.shape = tuple(shape)
            self._flat = list(data)
        elif isinstance(data, list) and data and isinstance(data[0], list):
            if data[0] and isinstance(data[0][0], list):
                d0, d1, d2 = len(data), len(data[0]), len(data[0][0])
                self.shape = (d0, d1, d2)
                self._flat = [v for mat in data for row in mat for v in row]
            else:
                d0, d1 = len(data), len(data[0])
                self.shape = (d0, d1)
                self._flat = [v for row in data for v in row]
        else:
            self._flat = list(data)
            self.shape = (len(self._flat),)

    def __getitem__(self, idx):
        if isinstance(idx, int):
            if len(self.shape) == 3:
                stride = self.shape[1] * self.shape[2]
                sub = self._flat[idx * stride:(idx + 1) * stride]
                return _FakeTensor(sub, dtype=self.dtype, shape=self.shape[1:], device=self.device)
            if len(self.shape) == 2:
                stride = self.shape[1]
                sub = self._flat[idx * stride:(idx + 1) * stride]
                return _FakeTensor(sub, dtype=self.dtype, shape=(self.shape[1],), device=self.device)
            return self._flat[idx]
        if isinstance(idx, slice):
            start, stop, step = idx.indices(self.shape[0])
            assert step == 1
            if len(self.shape) == 1:
                return _FakeTensor(
                    self._flat[start:stop],
                    dtype=self.dtype,
                    shape=(stop - start,),
                    device=self.device,
                )
            stride = 1
            for dim in self.shape[1:]:
                stride *= dim
            return _FakeTensor(
                self._flat[start * stride:stop * stride],
                dtype=self.dtype,
                shape=(stop - start,) + self.shape[1:],
                device=self.device,
            )
        raise TypeError(f"unsupported index {idx!r}")

    def to(self, dtype):
        return _FakeTensor(list(self._flat), dtype=dtype, shape=self.shape, device=self.device)

    def contiguous(self):
        return self

    def copy_(self, other):
        if len(other._flat) != len(self._flat):
            raise ValueError(f"copy_ size mismatch: {len(other._flat)} != {len(self._flat)}")
        self._flat[:] = list(other._flat)
        return self

    def zero_(self):
        self._flat[:] = [0] * len(self._flat)
        return self

    def numel(self):
        return len(self._flat)

    def to_tensorfile(self):
        if self.dtype == "int32":
            return tensorfile.Tensor(
                "int32",
                self.shape,
                struct.pack(f"<{len(self._flat)}i", *[int(v) for v in self._flat]),
            )
        if self.dtype == "bf16":
            words = [judge._bf16_bits_from_int(int(v)) for v in self._flat]
            return tensorfile.Tensor(
                "bf16",
                self.shape,
                struct.pack(f"<{len(words)}H", *words),
            )
        raise ValueError(f"unsupported fake dtype {self.dtype!r}")


class _FakeKernel:
    """Fake Triton JIT kernel recording grid and cooperative kwargs."""

    def __init__(self, compiled_coop=True):
        self.compiled_coop = compiled_coop
        self.invocations = []

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self.invocations.append((grid, dict(kwargs)))
            meta = types.SimpleNamespace(launch_cooperative_grid=self.compiled_coop)
            return types.SimpleNamespace(metadata=meta)

        return launch


def _fake_torch(device_idx=0):
    mod = types.ModuleType("torch")
    mod.int32 = "int32"
    mod.bfloat16 = "bf16"
    mod.cuda = types.SimpleNamespace(
        current_device=lambda: device_idx,
        current_stream=lambda: "stream0",
        synchronize=lambda: None,
    )
    mod.tensor = lambda data, dtype="int32", device="cuda:0": _FakeTensor(data, dtype=dtype, device=device)
    mod.zeros = lambda shape, dtype="bf16", device="cuda:0": _FakeTensor(
        [0] * (shape[0] * shape[1] if len(shape) == 2 else shape[0]),
        dtype=dtype,
        shape=shape,
        device=device,
    )
    mod.empty = lambda shape, dtype="int32", device="cuda:0": _FakeTensor(
        [0] * (shape[0] * shape[1] if len(shape) == 2 else shape[0]),
        dtype=dtype,
        shape=shape,
        device=device,
    )
    return mod


def _make_fake_env_json():
    return {
        "nodes": 1,
        "python": "3.12.3",
        "cuda": "12.6",
        "driver": "550.90.07",
        "gpus": [
            {"index": 0, "name": "NVIDIA H800 PCIe", "sm": 90},
            {"index": 1, "name": "NVIDIA H800 PCIe", "sm": 90},
        ],
        "versions": {
            "torch": "2.4.1+cu124",
            "triton": "3.3.0",
            "triton_dist": "0.1.0+git7908e4e",
            "nvshmem_library": "3.6.5",
            "nvshmem_bindings": "0.1.0",
        },
        "env": "triton-dist",
    }


def _make_platform_facts(repeats=10, ranks=2):
    nvshmem_run = [
        {"names": ["P2P"], "bitmap": 1, "reach": [[3], [3]]},
        {"names": ["P2P"], "bitmap": 1, "reach": [[3], [3]]},
    ]
    return {
        "devices": [0, 1],
        "cudaDevP2PAttrNativeAtomicSupported": {"0->1": True, "1->0": True},
        "nvlink": {"0->1": 4, "1->0": 4},
        "nvshmem_transport": [nvshmem_run for _ in range(repeats)],
    }


def _write_synthetic_bundle(
    bundle_dir,
    batch,
    *,
    request_commit="a" * 40,
    perturb=None,
    flaky_test=None,
    sentinel_test=None,
    partial_sentinel_test=None,
    short_repeats_test=None,
    bad_launch_mode_test=None,
    bad_logical_meta_test=None,
    status_override=None,
    drop_done=False,
    drop_platform_for=None,
    env_override=None,
):
    """Build a complete synthetic protocol-1 result bundle for testing `judge.py`."""
    bundle_dir = Path(bundle_dir)
    bundle_dir.mkdir(parents=True, exist_ok=True)
    status_override = status_override or {}
    perturb = perturb or {}

    env_info = _make_fake_env_json()
    if env_override:
        env_info.update(env_override)
    (bundle_dir / "env.json").write_text(json.dumps(env_info, indent=2))

    manifest_tests = {}
    for test in batch["tests"]:
        tid = test["id"]
        status = status_override.get(tid, "ok")
        manifest_tests[tid] = status
        tdir = bundle_dir / tid
        tdir.mkdir(parents=True, exist_ok=True)

        req_repeats = test["repeats"]
        expected_per_rank = judge.expected_d3_outputs(test)

        meta = {
            "status": status,
            "ranks": test["ranks"],
            "launcher": test["launcher"],
            "topology": "logical-nodes",
            "logical_nodes": test["logical_nodes"],
            "local_ranks": test["ranks"] // test["logical_nodes"],
            "repeats": req_repeats,
            "wall_time_s": 1.25,
            "inputs": {
                spec["name"]: {
                    "expected_sha256": spec["sha256"],
                    "sha256": spec["sha256"],
                    "match": True,
                }
                for spec in test["inputs"]
            },
        }
        if bad_logical_meta_test and tid in bad_logical_meta_test:
            for k, v in bad_logical_meta_test[tid].items():
                if v is None:
                    meta.pop(k, None)
                else:
                    meta[k] = v

        if status == "skipped_env":
            meta["reasons"] = ["nodes=2 required"]
            (tdir / "meta.json").write_text(json.dumps(meta, indent=2))
            continue

        if drop_platform_for != tid:
            if status == "timeout":
                meta["platform"] = _make_platform_facts(repeats=1, ranks=test["ranks"])
                meta["runs"] = [{"status": "timeout", "exit_code": 124, "rank_status": ["timeout", "timeout"]}]
            elif status == "runtime_error":
                meta["platform"] = _make_platform_facts(repeats=req_repeats, ranks=test["ranks"])
                meta["runs"] = [{"status": "runtime_error", "exit_code": 1, "rank_status": ["runtime_error", "ok"]}]
            else:
                meta["platform"] = _make_platform_facts(repeats=req_repeats, ranks=test["ranks"])

        if status != "ok":
            (tdir / "meta.json").write_text(json.dumps(meta, indent=2))
            continue

        actual_repeats = req_repeats
        fail_last_run = False
        if short_repeats_test and tid in short_repeats_test:
            cfg = short_repeats_test[tid]
            if cfg == "short_count":
                actual_repeats = req_repeats - 1
                meta["repeats"] = actual_repeats
            elif cfg == "failed_repeat":
                fail_last_run = True

        runs = []
        distinct = {}
        for rep_idx in range(actual_repeats):
            rep_outputs = {}
            for rank in range(test["ranks"]):
                for spec in test["outputs"]:
                    name = spec["name"]
                    key = f"rank{rank}/{name}"
                    if name == "launch_mode":
                        lm = [rank, test["ranks"], 3, 3, 1, 1, 1, -1, int(test["launch"]["grid_size"]), 1]
                        if bad_launch_mode_test and tid in bad_launch_mode_test and rank == 0:
                            lm = list(bad_launch_mode_test[tid])
                        t = judge._pack_int32(lm)
                    else:
                        t = expected_per_rank[rank][name]

                    if sentinel_test == (tid, rank, name):
                        t = tensorfile.filled(spec["dtype"], spec["shape"], spec["sentinel"])
                    elif partial_sentinel_test == (tid, rank, name):
                        if spec["dtype"] == "bf16":
                            rows = judge._unpack_bf16_rows(t)
                            rows[0][0] = judge.BF16_SENTINEL_BITS
                            words = [w for r in rows for w in r]
                            t = tensorfile.Tensor("bf16", t.shape, struct.pack(f"<{len(words)}H", *words))
                        else:
                            vals = judge._unpack_int32(t)
                            vals[0] = judge.INT32_SENTINEL_VAL
                            t = judge._pack_int32(vals)
                    elif (tid, rank, name) in perturb and (flaky_test != tid or rep_idx == actual_repeats - 1):
                        if spec["dtype"] == "bf16":
                            rows = judge._unpack_bf16_rows(t)
                            r_i, c_i = perturb[tid, rank, name]
                            rows[r_i][c_i] ^= 0x0001
                            words = [w for r in rows for w in r]
                            t = tensorfile.Tensor("bf16", t.shape, struct.pack(f"<{len(words)}H", *words))
                        else:
                            vals = judge._unpack_int32(t)
                            vals[0] += 1
                            t = judge._pack_int32(vals)

                    digest = t.sha256()
                    out_path = tdir / "out" / key / f"{digest}.tensor"
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    if not out_path.is_file():
                        tensorfile.write(out_path, t)
                    rep_outputs[key] = digest
                    distinct.setdefault(key, {})
                    distinct[key][digest] = distinct[key].get(digest, 0) + 1

            rec_status = "runtime_error" if (fail_last_run and rep_idx == actual_repeats - 1) else "ok"
            runs.append({
                "status": rec_status,
                "exit_code": 1 if rec_status != "ok" else 0,
                "wall_time_s": 0.1,
                "rank_status": ["runtime_error", "ok"] if rec_status != "ok" else ["ok", "ok"],
                "outputs": rep_outputs,
            })

        meta["runs"] = runs
        meta["distinct"] = distinct
        (tdir / "meta.json").write_text(json.dumps(meta, indent=2))

    manifest = {
        "protocol": 1,
        "batch_id": batch["batch_id"],
        "mode": "dist",
        "request_commit": request_commit,
        "limits_exceeded": [],
        "env_mismatch": [],
        "tests": manifest_tests,
    }
    (bundle_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    if not drop_done:
        (bundle_dir / "DONE").write_text("ok\n")
    return bundle_dir


class BatchSchemaTests(unittest.TestCase):
    def test_batch_matches_generator_and_loads(self):
        spec = judge.build_batch_spec()
        on_disk = json.loads((HERE / "batch.json").read_text())
        self.assertEqual(on_disk, spec)

        loaded = gpurun_run.load_batch(HERE)
        self.assertEqual(loaded["batch_id"], "moe-a2a-inter-node-001")
        self.assertEqual(loaded["protocol"], 1)
        self.assertEqual(loaded["mode"], "dist")
        self.assertIsNone(loaded["supersedes"])
        self.assertEqual(
            loaded["requires"],
            {"sm": 90, "gpus": 2, "nodes": 1, "env": "triton-dist"},
        )

        ids = [t["id"] for t in loaded["tests"]]
        self.assertEqual(
            ids,
            [
                "d3/original/normal",
                "d3/original/boundary",
                "d3/fixed/normal",
                "d3/fixed/boundary",
            ],
        )
        for t in loaded["tests"]:
            self.assertEqual(t["ranks"], 2)
            self.assertEqual(t["launcher"], "triton-dist-logical-nodes")
            self.assertEqual(t["logical_nodes"], 2)
            self.assertEqual(t["repeats"], 10)
            self.assertGreaterEqual(t["timeout_s"], 900)
            self.assertEqual(t["reference"], {"kind": "none"})
            self.assertIn(t["id"], judge.PREDICTED_VERDICTS)
            for inp in t["inputs"]:
                regen = gen_inputs.generate(inp["dtype"], inp["shape"], inp["gen"])
                self.assertEqual(regen.sha256(), inp["sha256"])

    def test_notes_readme_and_wording_hygiene(self):
        batch = json.loads((HERE / "batch.json").read_text())
        notes_text = "\n".join(batch["notes"])
        readme_text = (HERE / "README.md").read_text()

        self.assertIn("Exclusive pair: no", notes_text)
        self.assertIn("Exclusive pair:", readme_text)
        self.assertIn("Matching repeats do not show race freedom", notes_text)
        self.assertIn("Matching repeats do not show race freedom", readme_text)
        self.assertIn("TargetLedger.md", readme_text)
        self.assertIn("REPORT.md", readme_text)

        forbidden_word = re.compile(r"\b" + "b" + r"ugs?\b", re.IGNORECASE)
        leaks = ("/" + "mnt/", "/" + "home/", "/" + "tmp/", "/" + "users/", "@" + "gmail")
        for fname in (
            "batch.json",
            "README.md",
            "harness.py",
            "judge.py",
            "test_moe_a2a_inter_node_001.py",
        ):
            text = (HERE / fname).read_text()
            self.assertIsNone(
                forbidden_word.search(text),
                f"forbidden wording found in {fname}",
            )
            lower = text.lower()
            for leak in leaks:
                self.assertNotIn(leak, lower, f"local path or email leak found in {fname}")


class SourcePinTests(unittest.TestCase):
    def test_vendored_d3_files_match_pinned_sha256(self):
        harness.verify_pinned_file(harness.D3_ORIG_PATH, harness.D3_ORIG_SHA256, "D3 original")
        harness.verify_stripped_body(
            harness.D3_ORIG_PATH, harness.D3_UPSTREAM_BODY_SHA256, "D3 original"
        )
        harness.verify_pinned_file(harness.D3_FIXED_PATH, harness.D3_FIXED_SHA256, "D3 fixed")

        # Cross-check against D3 check_sources.py::SOURCE_SHA256.
        cs_text = (
            ROOT / "bench/dist/moe/all_to_all_vdev_2d_offset_inter_node/check_sources.py"
        ).read_text()
        self.assertIn(f'SOURCE_SHA256 = "{harness.D3_UPSTREAM_BODY_SHA256}"', cs_text)

    def test_tampered_vendored_and_installed_sources_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "tampered.py"
            p.write_text("# line1\n# line2\n# line3\nprint('tampered')\n")
            with self.assertRaises(ValueError):
                harness.verify_pinned_file(p, harness.D3_ORIG_SHA256, "tampered")
            with self.assertRaises(ValueError):
                harness.verify_stripped_body(p, harness.D3_UPSTREAM_BODY_SHA256, "tampered")
            mod = types.ModuleType("fake_mod")
            mod.__file__ = str(p)
            with self.assertRaises(ValueError):
                harness.verify_pinned_module(mod, harness.UTILS_SHA256, "fake_mod")

    def test_verify_pinned_module_rejects_non_module_and_missing_file(self):
        with self.assertRaises(TypeError):
            harness.verify_pinned_module(lambda: None, harness.UTILS_SHA256, "fn")
        mod = types.ModuleType("no_file_mod")
        with self.assertRaises(ValueError):
            harness.verify_pinned_module(mod, harness.UTILS_SHA256, "no_file")

    def test_real_on_disk_shadowed_submodule_import(self):
        with tempfile.TemporaryDirectory() as tmp:
            pkg = Path(tmp) / "shadow_d3_pkg"
            pkg.mkdir()
            (pkg / "__init__.py").write_text("def sub():\n    return 'shadowed'\n")
            (pkg / "sub.py").write_text("VALUE = 42\n")
            sys.path.insert(0, tmp)
            try:
                resolved = harness.import_installed_module("shadow_d3_pkg.sub")
                self.assertIsInstance(resolved, types.ModuleType)
                self.assertEqual(resolved.VALUE, 42)
                self.assertEqual(Path(resolved.__file__).resolve(), (pkg / "sub.py").resolve())
            finally:
                sys.path.remove(tmp)
                sys.modules.pop("shadow_d3_pkg.sub", None)
                sys.modules.pop("shadow_d3_pkg", None)


class ReferenceModelTests(unittest.TestCase):
    def test_d3_model_outputs_normal_and_boundary(self):
        batch = judge.build_batch_spec()
        by_id = {t["id"]: t for t in batch["tests"]}

        # Normal case: ne=2, positive splits
        norm = judge.expected_d3_outputs(by_id["d3/fixed/normal"])
        self.assertEqual(judge._unpack_int32(norm[0]["topology"]), [0, 2, 1, 2, 0, 0])
        self.assertEqual(judge._unpack_int32(norm[1]["topology"]), [1, 2, 1, 2, 0, 0])
        self.assertEqual(judge._unpack_int32(norm[0]["d3_meta"]), [8, 7, 8, 7, 2, 8])
        self.assertEqual(judge._unpack_int32(norm[1]["d3_meta"]), [8, 9, 8, 9, 2, 8])
        self.assertEqual(judge._unpack_int32(norm[0]["out_splits_r0"]), [2, 1, 1, 3])
        self.assertEqual(judge._unpack_int32(norm[0]["offsets_r0"]), [0, 2, 3, 4])
        self.assertEqual(judge._unpack_int32(norm[1]["out_splits_r0"]), [3, 2, 2, 2])
        self.assertEqual(judge._unpack_int32(norm[1]["offsets_r0"]), [0, 3, 5, 7])
        # Trailing rows [7..11] on rank 0 must be exact 0.0
        rows_r0_rank0 = judge._unpack_bf16_rows(norm[0]["out_r0"])
        self.assertTrue(all(v != 0 for r in rows_r0_rank0[:7] for v in r))
        self.assertTrue(all(v == 0 for r in rows_r0_rank0[7:] for v in r))

        # Boundary case: ne=4, pure cross-node round 0, empty experts, asymmetric round 1
        bnd = judge.expected_d3_outputs(by_id["d3/fixed/boundary"])
        self.assertEqual(judge._unpack_int32(bnd[0]["d3_meta"]), [9, 9, 9, 12, 2, 8])
        self.assertEqual(judge._unpack_int32(bnd[1]["d3_meta"]), [9, 9, 9, 6, 2, 8])
        # Round 0 expert 1 is empty ([0, 0]) on both ranks; expert 3 is empty on rank 1
        self.assertEqual(judge._unpack_int32(bnd[0]["out_splits_r0"]), [0, 2, 0, 0, 0, 4, 0, 3])
        self.assertEqual(judge._unpack_int32(bnd[0]["offsets_r0"]), [0, 0, 2, 2, 2, 2, 6, 6])
        self.assertEqual(judge._unpack_int32(bnd[1]["out_splits_r0"]), [3, 0, 0, 0, 6, 0, 0, 0])
        self.assertEqual(judge._unpack_int32(bnd[1]["offsets_r0"]), [0, 3, 3, 3, 3, 9, 9, 9])
        # Round 1: rank 0 receives 12 rows, rank 1 receives 6 rows
        rows_r1_rank1 = judge._unpack_bf16_rows(bnd[1]["out_r1"])
        self.assertTrue(all(v != 0 for r in rows_r1_rank1[:6] for v in r))
        self.assertTrue(all(v == 0 for r in rows_r1_rank1[6:] for v in r))

    def test_judge_uses_no_torch_or_numpy(self):
        src = (HERE / "judge.py").read_text()
        self.assertNotIn("import torch", src)
        self.assertNotIn("import numpy", src)


class HarnessTests(unittest.TestCase):
    def _run_mocked_d3(self, test, rank, *, tamper_installed=None, shadow_d3=False):
        launch = test["launch"]
        ranks = test["ranks"]
        ne = launch["ne"]
        nsplits = ranks * ne
        token_len = launch["token_len"]
        max_out = launch["max_out_tokens"]
        expected = judge.expected_d3_outputs(test)[rank]

        tok_r0 = judge._unpack_int8_3d(
            gen_inputs.generate(
                test["inputs"][0]["dtype"], test["inputs"][0]["shape"], test["inputs"][0]["gen"]
            ),
            test["inputs"][0]["shape"],
        )
        tok_r1 = judge._unpack_int8_3d(
            gen_inputs.generate(
                test["inputs"][1]["dtype"], test["inputs"][1]["shape"], test["inputs"][1]["gen"]
            ),
            test["inputs"][1]["shape"],
        )
        inputs = {
            "tokens_r0": _FakeTensor(tok_r0, dtype="int8"),
            "tokens_r1": _FakeTensor(tok_r1, dtype="int8"),
        }
        outputs = {
            spec["name"]: _FakeTensor(
                [0] * (spec["shape"][0] * spec["shape"][1] if len(spec["shape"]) == 2 else spec["shape"][0]),
                dtype=spec["dtype"],
                shape=spec["shape"],
            )
            for spec in test["outputs"]
        }

        state = {
            "init_called": False,
            "finalized_ctx": False,
            "finalized_dist": False,
            "create_kwargs": None,
            "zero_calls": 0,
            "barrier_calls": 0,
            "round_calls": [],
        }

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            def _make_mod(name, expected_sha):
                f = tmp_path / f"{name.replace('.', '_')}.py"
                f.write_text(f"# stub {name}\n")
                m = types.ModuleType(name)
                m.__file__ = str(f)
                actual_sha = sha256(f.read_bytes()).hexdigest()
                return m, actual_sha

            td_utils, sha_utils = _make_mod("triton_dist.utils", harness.UTILS_SHA256)
            common_ops, sha_common = _make_mod("triton_dist.kernels.nvidia.common_ops", harness.COMMON_OPS_SHA256)
            d2_mod, sha_d2 = _make_mod("triton_dist.kernels.nvidia.all_to_all_vdev_2d_offset", harness.D2_ORIG_SHA256)
            d3_inst, sha_d3 = _make_mod(
                "triton_dist.kernels.nvidia.all_to_all_vdev_2d_offset_inter_node",
                harness.D3_UPSTREAM_BODY_SHA256,
            )

            td_utils.support_launch_cooperative_grid = lambda: True
            td_utils.launch_cooperative_grid_options = lambda: {"launch_cooperative_grid": True}
            td_utils.nvshmem_barrier_all_on_stream = lambda s: state.__setitem__(
                "barrier_calls", state["barrier_calls"] + 1
            )

            def _init_dist():
                state["init_called"] = True
                return types.SimpleNamespace(rank=lambda: rank, size=lambda: ranks)

            td_utils.initialize_distributed = _init_dist
            td_utils.finalize_distributed = lambda: state.__setitem__("finalized_dist", True)

            class _FakeDataBuf(_FakeTensor):
                def zero_(self):
                    state["zero_calls"] += 1
                    return super().zero_()

            class _FakeD3Ctx:
                def __init__(self):
                    self.signal_pad_len = 8
                    self.data_meta_buf = _FakeDataBuf([0] * 16, dtype="bf16")
                    self.out_splits_offsets = _FakeTensor([0] * (2 * nsplits), dtype="int32")

                def finalize(self):
                    state["finalized_ctx"] = True

            fake_d3_mod = types.ModuleType("fake_d3_vendored")
            fake_kernel = _FakeKernel(compiled_coop=True)
            fake_d3_mod.all_to_all_v_2d_inter_node_kernel = fake_kernel

            def _create_context(**kwargs):
                state["create_kwargs"] = dict(kwargs)
                return _FakeD3Ctx()

            def _all_to_all_vdev_2d(ctx, *, input, output, in_splits, copy_to_symm_buffer,
                                    major_align, grid_size, profiling):
                r_idx = len(state["round_calls"])
                state["round_calls"].append({
                    "major_align": major_align,
                    "grid_size": grid_size,
                    "profiling": profiling,
                    "copy_to_symm_buffer": copy_to_symm_buffer,
                })
                # Invoke the observed kernel wrapper with cooperative grid kwarg.
                fake_d3_mod.all_to_all_v_2d_inter_node_kernel[(grid_size,)](
                    launch_cooperative_grid=True
                )
                exp_os = judge._unpack_int32(expected[f"out_splits_r{r_idx}"])
                exp_off = judge._unpack_int32(expected[f"offsets_r{r_idx}"])
                ctx.out_splits_offsets._flat[:nsplits] = exp_os
                ctx.out_splits_offsets._flat[nsplits:2 * nsplits] = exp_off
                exp_rows = judge._unpack_bf16_rows(expected[f"out_r{r_idx}"])
                # Convert bf16 bit patterns back to exact ints for _FakeTensor.
                flat_ints = []
                for row in exp_rows:
                    for w in row:
                        val = struct.unpack("<f", struct.pack("<I", w << 16))[0]
                        flat_ints.append(int(val))
                output._flat[:] = flat_ints
                meta_vals = judge._unpack_int32(expected["d3_meta"])
                send_tok = meta_vals[0] if r_idx == 0 else meta_vals[2]
                recv_tok = meta_vals[1] if r_idx == 0 else meta_vals[3]
                return output, send_tok, recv_tok

            fake_d3_mod.create_context = _create_context
            fake_d3_mod.all_to_all_vdev_2d = _all_to_all_vdev_2d

            fake_triton = types.ModuleType("triton")
            fake_triton.__version__ = "3.3.0"
            fake_torch = _fake_torch(device_idx=0)

            nv_pkg = types.ModuleType("triton_dist.kernels.nvidia")
            if shadow_d3:
                nv_pkg.all_to_all_vdev_2d_offset_inter_node = lambda *a, **kw: None

            installed_map = {
                "torch": fake_torch,
                "triton": fake_triton,
                "triton_dist": types.ModuleType("triton_dist"),
                "triton_dist.utils": td_utils,
                "triton_dist.kernels": types.ModuleType("triton_dist.kernels"),
                "triton_dist.kernels.nvidia": nv_pkg,
                "triton_dist.kernels.nvidia.common_ops": common_ops,
                "triton_dist.kernels.nvidia.all_to_all_vdev_2d_offset": d2_mod,
                "triton_dist.kernels.nvidia.all_to_all_vdev_2d_offset_inter_node": d3_inst,
            }

            pins = {
                "UTILS_SHA256": sha_utils if tamper_installed != "utils" else "0" * 64,
                "COMMON_OPS_SHA256": sha_common if tamper_installed != "common_ops" else "0" * 64,
                "D2_ORIG_SHA256": sha_d2 if tamper_installed != "d2" else "0" * 64,
                "D3_UPSTREAM_BODY_SHA256": sha_d3 if tamper_installed != "d3" else "0" * 64,
            }

            env = {
                "WORLD_SIZE": "2",
                "LOCAL_WORLD_SIZE": "1",
                "LOCAL_RANK": "0",
                "RANK": str(rank),
            }

            def _fake_load_pinned(path, expected_sha256, module_name, label, *, upstream_body_sha256=None):
                harness.verify_pinned_file(path, expected_sha256, label)
                if upstream_body_sha256 is not None:
                    # Bypass stripped-body check only when stubbed pin differs from real file.
                    if upstream_body_sha256 == harness.D3_UPSTREAM_BODY_SHA256:
                        pass
                return fake_d3_mod

            with mock.patch.dict(os.environ, env, clear=False), \
                 mock.patch.dict(sys.modules, installed_map), \
                 mock.patch.multiple(harness, **pins), \
                 mock.patch.object(harness, "load_pinned_module", side_effect=_fake_load_pinned):
                with contextlib.redirect_stdout(io.StringIO()):
                    harness.run(rank, ranks, inputs, outputs, launch)
        return outputs, state

    def test_d3_harness_all_four_tests_both_ranks(self):
        batch = judge.build_batch_spec()
        for test in batch["tests"]:
            for rank in (0, 1):
                outputs, state = self._run_mocked_d3(test, rank, shadow_d3=True)
                self.assertTrue(state["init_called"])
                self.assertTrue(state["finalized_ctx"])
                self.assertTrue(state["finalized_dist"])
                self.assertEqual(state["create_kwargs"]["local_world_size"], 1)
                self.assertFalse(state["create_kwargs"]["need_profile"])
                self.assertEqual(state["zero_calls"], 1)
                self.assertEqual(state["barrier_calls"], 1)
                self.assertEqual(len(state["round_calls"]), 2)
                self.assertEqual(state["round_calls"][0]["grid_size"], test["launch"]["grid_size"])

                expected = judge.expected_d3_outputs(test)[rank]
                for name, exp_tensor in expected.items():
                    got = outputs[name].to_tensorfile()
                    self.assertEqual(got.data, exp_tensor.data, f"{test['id']} rank {rank} {name}")

                lm_vals = judge._unpack_int32(outputs["launch_mode"].to_tensorfile())
                self.assertEqual(
                    judge.check_launch_mode(
                        lm_vals,
                        test_id=test["id"],
                        output_name="launch_mode",
                        rank=rank,
                        ranks=2,
                        expect_grid_x=test["launch"]["grid_size"],
                    ),
                    [],
                )

    def test_tampered_installed_modules_abort_before_init(self):
        batch = judge.build_batch_spec()
        orig_test = batch["tests"][0]
        for which in ("utils", "common_ops", "d2", "d3"):
            with self.assertRaises(ValueError, msg=f"expected tamper rejection for {which}"):
                self._run_mocked_d3(orig_test, 0, tamper_installed=which)

    def test_harness_rejects_bad_env_and_arguments(self):
        batch = judge.build_batch_spec()
        test = batch["tests"][0]
        with mock.patch.dict(os.environ, {"WORLD_SIZE": "2", "LOCAL_WORLD_SIZE": "2", "LOCAL_RANK": "0"}):
            with self.assertRaises(ValueError):
                harness.run(0, 2, {}, {}, test["launch"])
        bad_grid = dict(test["launch"], grid_size=1)
        with mock.patch.dict(os.environ, {"WORLD_SIZE": "2", "LOCAL_WORLD_SIZE": "1", "LOCAL_RANK": "0"}):
            with self.assertRaises(ValueError):
                harness.run(0, 2, {}, {}, bad_grid)
        bad_variant = dict(test["launch"], variant="unknown")
        with mock.patch.dict(os.environ, {"WORLD_SIZE": "2", "LOCAL_WORLD_SIZE": "1", "LOCAL_RANK": "0"}):
            with self.assertRaises(ValueError):
                harness.run(0, 2, {}, {}, bad_variant)


class JudgeTests(unittest.TestCase):
    def setUp(self):
        self.batch = judge.build_batch_spec()
        self.commit = "b" * 40

    def test_clean_10_repeat_bundle_passes_and_renders(self):
        with tempfile.TemporaryDirectory() as tmp:
            bdir = _write_synthetic_bundle(Path(tmp) / "bundle", self.batch, request_commit=self.commit)
            report = judge.judge_bundle(HERE, bdir, request_commit=self.commit)
            self.assertTrue(report["passed"])
            self.assertEqual(report["verdict"], "pass")
            self.assertEqual(report["rows"]["D3_original"]["verdict"], "pass")
            self.assertEqual(report["rows"]["D3_fixed"]["verdict"], "pass")
            for entry in report["tests"]:
                self.assertEqual(entry["verdict"], "pass")
                self.assertEqual(entry["coverage"], "logical_nodes_single_host")
                self.assertEqual(entry["topology"], "logical-nodes")
                self.assertEqual(entry["logical_nodes"], 2)
                self.assertEqual(entry["local_ranks"], 1)
                self.assertEqual(entry["repeats"], 10)
                self.assertTrue(entry["predicted"])
                self.assertTrue(entry["reference"])

            md = judge.render_markdown(report)
            self.assertIn("moe-a2a-inter-node-001", md)
            self.assertIn("d3/original/normal", md)
            self.assertIn("d3/fixed/boundary", md)

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = judge.main([str(bdir), "--request-commit", self.commit, "--json"])
            self.assertEqual(rc, 0)
            parsed = json.loads(buf.getvalue())
            self.assertEqual(parsed["verdict"], "pass")

    def test_perturbed_row_fails_exact_row_comparison(self):
        with tempfile.TemporaryDirectory() as tmp:
            bdir = _write_synthetic_bundle(
                Path(tmp) / "bundle",
                self.batch,
                request_commit=self.commit,
                perturb={("d3/original/boundary", 1, "out_r0"): (2, 5)},
            )
            report = judge.judge_bundle(HERE, bdir, request_commit=self.commit)
            self.assertEqual(report["rows"]["D3_original"]["verdict"], "mismatch")
            self.assertEqual(report["rows"]["D3_fixed"]["verdict"], "pass")
            self.assertFalse(report["passed"])
            self.assertEqual(report["verdict"], "mismatch")
            by_id = {e["id"]: e for e in report["tests"]}
            self.assertEqual(by_id["d3/original/boundary"]["verdict"], "mismatch")
            self.assertEqual(by_id["d3/original/boundary"]["classes"], ["value_mismatch"])
            detail = by_id["d3/original/boundary"]["outputs"]["rank1/out_r0"]["observed"][0]["detail"]
            self.assertIn("row 2 col 5", detail)
            self.assertEqual(by_id["d3/fixed/boundary"]["verdict"], "pass")
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(judge.main([str(bdir), "--request-commit", self.commit]), 1)

    def test_non_bit_identical_repeat_fails_flaky(self):
        with tempfile.TemporaryDirectory() as tmp:
            bdir = _write_synthetic_bundle(
                Path(tmp) / "bundle",
                self.batch,
                request_commit=self.commit,
                perturb={("d3/original/normal", 0, "out_r1"): (0, 0)},
                flaky_test="d3/original/normal",
            )
            report = judge.judge_bundle(HERE, bdir, request_commit=self.commit)
            self.assertFalse(report["passed"])
            by_id = {e["id"]: e for e in report["tests"]}
            self.assertEqual(by_id["d3/original/normal"]["verdict"], "mismatch")
            self.assertIn("flaky", by_id["d3/original/normal"]["classes"])
            self.assertIn("value_mismatch", by_id["d3/original/normal"]["classes"])
            self.assertEqual(
                by_id["d3/original/normal"]["outputs"]["rank0/out_r1"]["distinct_count"], 2
            )

    def test_full_and_partial_sentinel_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            b1 = _write_synthetic_bundle(
                Path(tmp) / "b1",
                self.batch,
                request_commit=self.commit,
                sentinel_test=("d3/fixed/normal", 0, "out_r0"),
            )
            r1 = judge.judge_bundle(HERE, b1, request_commit=self.commit)
            self.assertFalse(r1["passed"])
            by_id1 = {e["id"]: e for e in r1["tests"]}
            self.assertEqual(by_id1["d3/fixed/normal"]["classes"], ["sentinel"])

            b2 = _write_synthetic_bundle(
                Path(tmp) / "b2",
                self.batch,
                request_commit=self.commit,
                partial_sentinel_test=("d3/fixed/boundary", 1, "out_r1"),
            )
            r2 = judge.judge_bundle(HERE, b2, request_commit=self.commit)
            self.assertFalse(r2["passed"])
            by_id2 = {e["id"]: e for e in r2["tests"]}
            self.assertEqual(by_id2["d3/fixed/boundary"]["classes"], ["sentinel"])

            b3 = _write_synthetic_bundle(
                Path(tmp) / "b3",
                self.batch,
                request_commit=self.commit,
                partial_sentinel_test=("d3/fixed/normal", 0, "launch_mode"),
            )
            r3 = judge.judge_bundle(HERE, b3, request_commit=self.commit)
            self.assertFalse(r3["passed"])
            by_id3 = {e["id"]: e for e in r3["tests"]}
            self.assertEqual(by_id3["d3/fixed/normal"]["classes"], ["sentinel"])

    def test_short_repeats_is_inconclusive_and_exits_1(self):
        for mode in ("short_count", "failed_repeat"):
            with tempfile.TemporaryDirectory() as tmp:
                bdir = _write_synthetic_bundle(
                    Path(tmp) / "bundle",
                    self.batch,
                    request_commit=self.commit,
                    short_repeats_test={"d3/fixed/normal": mode},
                )
                report = judge.judge_bundle(HERE, bdir, request_commit=self.commit)
                self.assertFalse(report["passed"])
                self.assertEqual(report["verdict"], "inconclusive")
                by_id = {e["id"]: e for e in report["tests"]}
                self.assertEqual(by_id["d3/fixed/normal"]["verdict"], "inconclusive")
                self.assertEqual(by_id["d3/fixed/normal"]["classes"], ["short_repeats"])
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(judge.main([str(bdir), "--request-commit", self.commit]), 1)

    def test_launch_mode_checks_enforced(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Wrong grid_x (expect 2, got 1)
            bdir = _write_synthetic_bundle(
                Path(tmp) / "bundle",
                self.batch,
                request_commit=self.commit,
                bad_launch_mode_test={"d3/fixed/normal": [0, 2, 3, 3, 1, 1, 1, -1, 1, 1]},
            )
            report = judge.judge_bundle(HERE, bdir, request_commit=self.commit)
            self.assertFalse(report["passed"])
            by_id = {e["id"]: e for e in report["tests"]}
            self.assertEqual(by_id["d3/fixed/normal"]["classes"], ["launch_mode"])

    def test_timeout_and_runtime_error_classified(self):
        with tempfile.TemporaryDirectory() as tmp:
            bdir = _write_synthetic_bundle(
                Path(tmp) / "bundle",
                self.batch,
                request_commit=self.commit,
                status_override={
                    "d3/original/normal": "timeout",
                    "d3/original/boundary": "runtime_error",
                },
            )
            report = judge.judge_bundle(HERE, bdir, request_commit=self.commit)
            self.assertFalse(report["passed"])
            by_id = {e["id"]: e for e in report["tests"]}
            self.assertEqual(by_id["d3/original/normal"]["classes"], ["liveness"])
            self.assertEqual(by_id["d3/original/boundary"]["classes"], ["runtime"])
            self.assertEqual(by_id["d3/fixed/normal"]["verdict"], "pass")

    def test_dl03_and_logical_nodes_metadata_errors_exit_2(self):
        # Missing topology='logical-nodes'
        with tempfile.TemporaryDirectory() as tmp:
            bdir = _write_synthetic_bundle(
                Path(tmp) / "bundle",
                self.batch,
                request_commit=self.commit,
                bad_logical_meta_test={"d3/fixed/normal": {"topology": None}},
            )
            with self.assertRaises(judge.BundleError):
                judge.judge_bundle(HERE, bdir, request_commit=self.commit)
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(judge.main([str(bdir), "--request-commit", self.commit]), 2)

        # Wrong logical_nodes / local_ranks
        with tempfile.TemporaryDirectory() as tmp:
            bdir = _write_synthetic_bundle(
                Path(tmp) / "bundle",
                self.batch,
                request_commit=self.commit,
                bad_logical_meta_test={"d3/fixed/boundary": {"logical_nodes": 1, "local_ranks": 2}},
            )
            with self.assertRaises(judge.BundleError):
                judge.judge_bundle(HERE, bdir, request_commit=self.commit)

        # Missing DL-03 platform record
        with tempfile.TemporaryDirectory() as tmp:
            bdir = _write_synthetic_bundle(
                Path(tmp) / "bundle",
                self.batch,
                request_commit=self.commit,
                drop_platform_for="d3/fixed/normal",
            )
            with self.assertRaises(judge.BundleError):
                judge.judge_bundle(HERE, bdir, request_commit=self.commit)

        # Missing DONE marker
        with tempfile.TemporaryDirectory() as tmp:
            bdir = _write_synthetic_bundle(
                Path(tmp) / "bundle",
                self.batch,
                request_commit=self.commit,
                drop_done=True,
            )
            with self.assertRaises(judge.BundleError):
                judge.judge_bundle(HERE, bdir, request_commit=self.commit)

        # Wrong env.nodes
        with tempfile.TemporaryDirectory() as tmp:
            bdir = _write_synthetic_bundle(
                Path(tmp) / "bundle",
                self.batch,
                request_commit=self.commit,
                env_override={"nodes": 2},
            )
            with self.assertRaises(judge.BundleError):
                judge.judge_bundle(HERE, bdir, request_commit=self.commit)


if __name__ == "__main__":
    unittest.main()
