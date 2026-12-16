#!/usr/bin/env python3
"""CPU self-tests for batch `moe-coop-launch-002` (batch schema, harness, judge).

No GPU, torch, triton, or triton_dist installation required.
"""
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
for p in (str(SCRIPTS), str(ROOT), str(BATCH_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from experiments.interp_gpu.smoke.platform_fixture import platform_record  # noqa: E402
from gpurun import run as gpurun_run  # noqa: E402
from interp import tensorfile  # noqa: E402
import harness  # noqa: E402
import judge  # noqa: E402


class _FakeTensor:
    """Minimal stand-in for a torch.Tensor on CPU unit tests."""

    def __init__(self, data, dtype, device="cuda:0"):
        self.data = data
        self.dtype = dtype
        self.device = device

    def to(self, dtype):
        return _FakeTensor(self.data, dtype, self.device)

    def unsqueeze(self, _axis):
        return _FakeTensor([[v] for v in self.data], self.dtype, self.device)

    def expand(self, nrows, ncols):
        return _FakeTensor([[row[0]] * ncols for row in self.data[:nrows]], self.dtype, self.device)

    def contiguous(self):
        return self

    def copy_(self, other):
        self.data = other.data
        return self

    def __getitem__(self, key):
        if isinstance(key, tuple) and isinstance(key[0], slice):
            return _FakeTensor(self.data[key[0]], self.dtype, self.device)
        return self.data[key]


def _make_fake_torch():
    mod = types.ModuleType("torch")
    mod.int32 = "int32"
    mod.int64 = "int64"
    mod.float16 = "fp16"
    mod.bfloat16 = "bf16"
    mod.cuda = types.SimpleNamespace(synchronize=lambda: None)
    mod.arange = lambda start, end, dtype=None, device=None: _FakeTensor(list(range(start, end)), dtype, device)
    mod.full = lambda shape, fill, dtype=None, device=None: _FakeTensor([[fill] * shape[1] for _ in range(shape[0])], dtype, device)
    mod.empty = lambda shape, dtype=None, device=None: _FakeTensor([[0.0] * shape[1] for _ in range(shape[0])], dtype, device)
    mod.tensor = lambda vals, dtype=None, device=None: _FakeTensor(list(vals), dtype, device)
    return mod


class _FakeKernel:
    def __init__(self, compiled_coop=True):
        self.compiled_coop = compiled_coop
        self.seen = []

    def __getitem__(self, grid):
        def call(*args, **kwargs):
            self.seen.append((grid, kwargs))
            return types.SimpleNamespace(metadata=types.SimpleNamespace(launch_cooperative_grid=self.compiled_coop))
        return call


def _write_pack_bf16(rows):
    words = []
    for row in rows:
        for val in row:
            bits = struct.unpack("<I", struct.pack("<f", float(val)))[0] >> 16
            words.append(bits)
    return tensorfile.Tensor("bf16", [len(rows), len(rows[0])], struct.pack(f"<{len(words)}H", *words))


def _write_pack_fp16(rows):
    words = []
    for row in rows:
        for val in row:
            bits = struct.unpack("<H", struct.pack("<e", float(val)))[0]
            words.append(bits)
    return tensorfile.Tensor("fp16", [len(rows), len(rows[0])], struct.pack(f"<{len(words)}H", *words))


def _write_pack_int32(vals):
    return tensorfile.Tensor("int32", [len(vals)], struct.pack(f"<{len(vals)}i", *vals))


def _write_pack_int64(vals):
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


def _make_synthetic_bundle(root, *, d2_lm_override=None, d6_lm_override=None, omit_done=False, bad_barrier=False,
                           atomic_override=None, drop_platform_for=()):
    bundle = Path(root)
    bundle.mkdir(parents=True, exist_ok=True)
    batch = json.loads((BATCH_DIR / "batch.json").read_text())
    (bundle / "manifest.json").write_text(json.dumps({"batch_id": batch["batch_id"], "protocol": 1}))
    (bundle / "env.json").write_text(json.dumps({"gpus": [{"sm": 90}, {"sm": 90}]}))
    if not omit_done:
        (bundle / "DONE").write_text("ok\n")

    for test in batch["tests"]:
        tid = test["id"]
        tdir = bundle / tid
        tdir.mkdir(parents=True, exist_ok=True)
        runs = []
        for _ in range(test["repeats"]):
            outputs = {}
            for r in range(test["ranks"]):
                if tid == "d2_v1/coop_launch":
                    lm = [r, 2, 3, 7, 1, 1, 1, -1, 2, 1]
                    if d2_lm_override is not None:
                        lm = list(d2_lm_override(r, lm))
                    outputs[f"rank{r}/launch_mode"] = _write_tensor_blob(tdir, r, "launch_mode", _write_pack_int32(lm))
                    exp_ex = judge.expected_d2_exchanged(r, 2, 2, 2, 64)
                    outputs[f"rank{r}/exchanged"] = _write_tensor_blob(tdir, r, "exchanged", _write_pack_bf16(exp_ex))
                else:
                    lm = [r, 2, 3, 7, 1, 1, 1, 1, 16, 1]
                    if d6_lm_override is not None:
                        lm = list(d6_lm_override(r, lm))
                    outputs[f"rank{r}/launch_mode"] = _write_tensor_blob(tdir, r, "launch_mode", _write_pack_int32(lm))
                    exp_cp = judge.expected_d6_copied(r, 8, 64)
                    outputs[f"rank{r}/copied"] = _write_tensor_blob(tdir, r, "copied", _write_pack_fp16(exp_cp))
                    bar = judge.expected_d6_barrier(r, 2)
                    if bad_barrier and r == 1:
                        bar = [0, 0]
                    outputs[f"rank{r}/barrier"] = _write_tensor_blob(tdir, r, "barrier", _write_pack_int64(bar))
            runs.append({"status": "ok", "rank_status": ["ok", "ok"], "outputs": outputs})
        meta = {
            "status": "ok",
            "ranks": test["ranks"],
            "launcher": test["launcher"],
            "runs": runs,
        }
        if tid not in drop_platform_for:
            platform = platform_record(test)
            if atomic_override is not None:
                platform["cudaDevP2PAttrNativeAtomicSupported"] = dict(atomic_override)
            meta["platform"] = platform
        (tdir / "meta.json").write_text(json.dumps(meta))
    return bundle


class BatchSchemaTests(unittest.TestCase):
    def test_batch_loads_under_gpurun(self):
        batch = gpurun_run.load_batch(BATCH_DIR)
        self.assertEqual(batch["batch_id"], "moe-coop-launch-002")
        self.assertEqual(batch["supersedes"], "moe-coop-launch-001")
        self.assertEqual(batch["mode"], "dist")
        self.assertEqual(batch["requires"], {"sm": 90, "gpus": 2, "nodes": 1, "env": "triton-dist"})
        self.assertEqual([t["id"] for t in batch["tests"]], ["d2_v1/coop_launch", "d6_copy_barrier/coop_launch"])
        for t in batch["tests"]:
            self.assertEqual(t["ranks"], 2)
            self.assertEqual(t["launcher"], "triton-dist")
            self.assertEqual(t["repeats"], 2)
            self.assertTrue(t["entry"].startswith("experiments/interp_gpu/batches/moe-coop-launch-002/"), t["entry"])


class HarnessTests(unittest.TestCase):
    def _run_with_version(self, triton_version, target):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            stub_files = {}
            for name in ("utils.py", "common_ops.py", "d2.py", "d6.py"):
                p = tmp_path / name
                p.write_text(f"# stub {name}\n")
                stub_files[name] = (p, sha256(p.read_bytes()).hexdigest())

            major, minor = harness.parse_version_major_minor(triton_version)
            coop_ok = (major, minor) >= (3, 3)

            td_utils = types.ModuleType("triton_dist.utils")
            td_utils.__file__ = str(stub_files["utils.py"][0])
            td_utils.support_launch_cooperative_grid = lambda: coop_ok
            td_utils.launch_cooperative_grid_options = lambda: ({"launch_cooperative_grid": True} if coop_ok else {})
            td_utils.initialize_distributed = lambda: None
            td_utils.finalize_distributed = lambda: None

            common_ops = types.ModuleType("triton_dist.kernels.nvidia.common_ops")
            common_ops.__file__ = str(stub_files["common_ops.py"][0])

            d2_kernel = _FakeKernel(compiled_coop=coop_ok)
            d2_mod = types.ModuleType("triton_dist.kernels.nvidia.all_to_all_vdev_2d_offset")
            d2_mod.__file__ = str(stub_files["d2.py"][0])
            d2_mod.all_to_all_v_2d_kernel = d2_kernel
            d2_mod.create_context = lambda **kw: types.SimpleNamespace(finalize=lambda: None, **kw)

            def fake_d2_op(ctx, **kw):
                d2_mod.all_to_all_v_2d_kernel[(kw["grid_size"],)](
                    **td_utils.launch_cooperative_grid_options(), num_warps=32
                )
                kw["output"].data = judge.expected_d2_exchanged(ctx.rank, ctx.world_size, ctx.ne, ctx.k, ctx.token_len_elem)
                return kw["output"]

            d2_mod.all_to_all_v_offset_op = fake_d2_op

            d6_kernel = _FakeKernel(compiled_coop=coop_ok)
            d6_mod = types.ModuleType("triton_dist.kernels.nvidia.allgather_group_gemm")
            d6_mod.__file__ = str(stub_files["d6.py"][0])
            d6_mod._copy_and_reset_and_barrier_all_kernel = d6_kernel

            class FakeD6Ctx:
                def __init__(self, **kw):
                    self.rank = kw["rank"]
                    self.num_ranks = kw["num_ranks"]
                    self.symm_workspace = _FakeTensor([[0.0] * kw["K"] for _ in range(kw["max_ntokens"])], "fp16")
                    self.symm_barrier = _FakeTensor([1 if j == self.rank else 0 for j in range(self.num_ranks)], "int64")

                def copy_and_reset_and_barrier_all_triton(self, local_data):
                    d6_mod._copy_and_reset_and_barrier_all_kernel[(16,)](
                        num_warps=32, use_cooperative=True, **td_utils.launch_cooperative_grid_options()
                    )
                    rows = len(local_data.data)
                    self.symm_workspace.data[self.rank * rows:(self.rank + 1) * rows] = local_data.data

                def finalize(self):
                    return None

            d6_mod.MoEAllGatherGroupGEMMTensorParallelContext = FakeD6Ctx

            fake_torch = _make_fake_torch()
            fake_triton = types.ModuleType("triton")
            fake_triton.__version__ = triton_version
            pkgs = {
                "torch": fake_torch,
                "triton": fake_triton,
                "triton_dist": types.ModuleType("triton_dist"),
                "triton_dist.utils": td_utils,
                "triton_dist.kernels": types.ModuleType("triton_dist.kernels"),
                "triton_dist.kernels.nvidia": types.ModuleType("triton_dist.kernels.nvidia"),
                "triton_dist.kernels.nvidia.common_ops": common_ops,
                "triton_dist.kernels.nvidia.all_to_all_vdev_2d_offset": d2_mod,
                "triton_dist.kernels.nvidia.allgather_group_gemm": d6_mod,
            }
            out_buf = io.StringIO()
            with mock.patch.dict(sys.modules, pkgs), \
                 mock.patch.dict(os.environ, {"LOCAL_RANK": "0", "LOCAL_WORLD_SIZE": "2"}), \
                 mock.patch.object(harness, "UTILS_SHA256", stub_files["utils.py"][1]), \
                 mock.patch.object(harness, "COMMON_OPS_SHA256", stub_files["common_ops.py"][1]), \
                 mock.patch.object(harness, "D2_SHA256", stub_files["d2.py"][1]), \
                 mock.patch.object(harness, "D6_SHA256", stub_files["d6.py"][1]), \
                 contextlib.redirect_stdout(out_buf):
                if target == "d2":
                    outputs = {
                        "launch_mode": _FakeTensor([0] * 10, "int32"),
                        "exchanged": _FakeTensor([[0.0] * 64 for _ in range(8)], "bf16"),
                    }
                    harness.run_d2_v1(
                        0, 2, {}, outputs,
                        {"row": "D2", "ne": 2, "tokens_per_split": 2, "token_len": 64, "grid_size": 2, "major_align": 1},
                    )
                    return outputs["launch_mode"].data, out_buf.getvalue()
                outputs = {
                    "launch_mode": _FakeTensor([0] * 10, "int32"),
                    "copied": _FakeTensor([[0.0] * 64 for _ in range(8)], "fp16"),
                    "barrier": _FakeTensor([0, 0], "int64"),
                }
                harness.run_d6_copy_barrier(0, 2, {}, outputs, {"row": "D6", "rows": 8, "K": 64})
                return outputs["launch_mode"].data, out_buf.getvalue()

    def test_d2_cooperative_and_fallback_versions(self):
        lm_coop, log_coop = self._run_with_version("3.7.1", "d2")
        self.assertEqual(lm_coop, [0, 2, 3, 7, 1, 1, 1, -1, 2, 1])
        self.assertIn("moe-coop-launch rank 0:", log_coop)
        lm_fb, _ = self._run_with_version("3.2.0", "d2")
        self.assertEqual(lm_fb, [0, 2, 3, 2, 0, 0, -1, -1, 2, 0])

    def test_d6_cooperative_and_fallback_versions(self):
        lm_coop, log_coop = self._run_with_version("3.7.1", "d6")
        self.assertEqual(lm_coop, [0, 2, 3, 7, 1, 1, 1, 1, 16, 1])
        self.assertIn("moe-coop-launch rank 0:", log_coop)
        lm_fb, _ = self._run_with_version("3.2.0", "d6")
        self.assertEqual(lm_fb, [0, 2, 3, 2, 0, 0, -1, 1, 16, 0])


class JudgeTests(unittest.TestCase):
    def test_passing_bundle(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = _make_synthetic_bundle(tmp)
            ok, report = judge.judge_bundle(bundle)
            self.assertTrue(ok, report)

    def test_rejects_non_cooperative_launch(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = _make_synthetic_bundle(tmp, d2_lm_override=lambda _r, lm: lm[:6] + [-1] + lm[7:])
            ok, report = judge.judge_bundle(bundle)
            self.assertFalse(ok)
            self.assertTrue(any("launch_cooperative_grid=-1" in e for e in report["errors"]))

    def test_rejects_compiled_coop_false(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = _make_synthetic_bundle(tmp, d6_lm_override=lambda _r, lm: lm[:9] + [0])
            ok, report = judge.judge_bundle(bundle)
            self.assertFalse(ok)
            self.assertTrue(any("metadata.launch_cooperative_grid is False" in e for e in report["errors"]))

    def test_rejects_d2_singleton_grid(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = _make_synthetic_bundle(tmp, d2_lm_override=lambda _r, lm: lm[:8] + [1] + lm[9:])
            ok, report = judge.judge_bundle(bundle)
            self.assertFalse(ok)
            self.assertTrue(any("grid_x=1 != 2" in e for e in report["errors"]))

    def test_rejects_bad_barrier_and_missing_done(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = _make_synthetic_bundle(tmp, omit_done=True, bad_barrier=True)
            ok, report = judge.judge_bundle(bundle)
            self.assertFalse(ok)
            self.assertTrue(any("DONE" in e for e in report["errors"]))
            self.assertTrue(any("barrier" in e for e in report["errors"]))

    def test_a8_decision_rule_d2_attribute_1_0_missing_and_d6_unaffected(self):
        # Attribute 0 on 0->1 fails D2 (cites A8) naming A8 and 0->1, while D6 (non-A8) still passes.
        with tempfile.TemporaryDirectory() as tmp:
            bundle = _make_synthetic_bundle(tmp, atomic_override={"0->1": False, "1->0": True})
            ok, report = judge.judge_bundle(bundle)
            self.assertFalse(ok)
            self.assertFalse(report["tests"]["d2_v1/coop_launch"]["ok"])
            self.assertTrue(
                any("A8" in e and "0->1" in e and "reports 0" in e for e in report["tests"]["d2_v1/coop_launch"]["errors"])
            )
            self.assertTrue(report["tests"]["d6_copy_barrier/coop_launch"]["ok"])

        # Missing attribute for 0->1 fails D2 naming A8 and 0->1.
        with tempfile.TemporaryDirectory() as tmp:
            bundle = _make_synthetic_bundle(tmp, atomic_override={"1->0": True})
            ok, report = judge.judge_bundle(bundle)
            self.assertFalse(ok)
            self.assertFalse(report["tests"]["d2_v1/coop_launch"]["ok"])
            self.assertTrue(
                any("A8" in e and "0->1" in e and "missing" in e for e in report["tests"]["d2_v1/coop_launch"]["errors"])
            )

        # Missing platform record entirely fails D2 naming A8 and 0->1.
        with tempfile.TemporaryDirectory() as tmp:
            bundle = _make_synthetic_bundle(tmp, drop_platform_for=("d2_v1/coop_launch",))
            ok, report = judge.judge_bundle(bundle)
            self.assertFalse(ok)
            self.assertFalse(report["tests"]["d2_v1/coop_launch"]["ok"])
            self.assertTrue(
                any("A8" in e and "0->1" in e and "missing" in e for e in report["tests"]["d2_v1/coop_launch"]["errors"])
            )


if __name__ == "__main__":
    unittest.main()
