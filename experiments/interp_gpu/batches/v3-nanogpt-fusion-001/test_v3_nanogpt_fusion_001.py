"""CPU-only unit tests for `v3-nanogpt-fusion-001` (V3.9 / #257).

Covers:
  1. `gpurun.run.load_batch`, `harness.build_batch()`, input hash verification, and
     exact `Check.lean` witness alignment (`WITNESS_X/W/B/RES` and expected outputs).
  2. SHA-256 source-pin verification and tamper rejection for all 4 pinned sources.
  3. Mock Triton execution of every positive and negative pair through
     `harness.original` and `harness.candidate` (including `enable_fp_fusion=False`
     and exact launch grids).
  4. Offline `judge.py` scoring: pass/agree, negative control kill, forbidden-outcome
     rejection on every test row (positive mismatch, negative accidental agreement,
     untouched sentinel, ULP boundary thresholds, NaN/Inf, non-ok status), external
     `--references`, and `BundleError` (exit 2).
"""
from __future__ import annotations

import contextlib
import importlib.util
import inspect
import io
import json
import math
from pathlib import Path
import shutil
import struct
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from gpurun import run  # noqa: E402
from interp import compare, gen_inputs, tensorfile  # noqa: E402


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {name} from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


HARNESS = _load_module("test_v3_nanogpt_fusion_harness", HERE / "harness.py")
JUDGE = _load_module("test_v3_nanogpt_fusion_judge", HERE / "judge.py")
SPEC_KERNELS = _load_module("test_nanogpt_fusion_spec_kernels", ROOT / HARNESS.NANOGPT_FUSION_KERNELS_REL)

COMMIT = "a" * 40


class _FakeTensor:
    """Minimal CPU stand-in for `torch.Tensor` preserving exact matrix values and metadata."""

    def __init__(self, shape, dtype, data=None, device="cuda:0", contiguous=True):
        self.shape = tuple(shape)
        self.dtype = dtype
        self.device = device
        self._contiguous = contiguous
        total = 1
        for d in self.shape:
            total *= d
        if data is None:
            self.data = [0.0 if dtype == "float32" else 0] * total
        else:
            self.data = list(data)
            assert len(self.data) == total

    def is_contiguous(self) -> bool:
        return self._contiguous

    def to(self, dtype):
        if dtype == "float32":
            return _FakeTensor(self.shape, "float32", [float(v) for v in self.data], device=self.device)
        if dtype == "int32":
            return _FakeTensor(self.shape, "int32", [int(v) for v in self.data], device=self.device)
        raise ValueError(f"unsupported dtype {dtype!r}")

    def matrix(self) -> list[list[float]]:
        rows, cols = self.shape
        return [self.data[r * cols : (r + 1) * cols] for r in range(rows)]


def _tensorfile_to_fake(tf: tensorfile.Tensor) -> _FakeTensor:
    if tf.dtype == "int32":
        vals = [v for (v,) in struct.iter_unpack("<i", tf.data)]
        return _FakeTensor(tf.shape, "int32", vals)
    if tf.dtype == "fp32":
        vals = [v for (v,) in struct.iter_unpack("<f", tf.data)]
        return _FakeTensor(tf.shape, "float32", vals)
    raise ValueError(tf.dtype)


def _fake_to_tensorfile(ft: _FakeTensor) -> tensorfile.Tensor:
    assert ft.dtype == "float32"
    return tensorfile.Tensor("fp32", ft.shape, struct.pack(f"<{len(ft.data)}f", *ft.data))


def _make_mock_runtime(calls: list):
    """Build fake `torch` and `triton` modules that execute kernel semantics into `_FakeTensor`."""

    class _FakeKernel:
        def __init__(self, fn):
            self.fn = fn

        def __getitem__(self, grid):
            def _invoke(*args, **kwargs):
                bind_kwargs = {k: v for k, v in kwargs.items() if k not in ("enable_fp_fusion", "num_warps", "num_stages")}
                inspect.signature(self.fn).bind(*args, **bind_kwargs)
                calls.append((self.fn.__name__, grid, kwargs))
                name = self.fn.__name__
                if name == "_dot":
                    lhs, rhs, bias, out, size, block, _aRow, _aK, _bCol, _bK, width, add_bias = args
                    b_vec = bias.data if add_bias else None
                    res = SPEC_KERNELS.linear_pass(lhs.matrix(), rhs.matrix(), b_vec, block=block)
                    out.data[:] = [v for row in res for v in row]
                elif name == "gelu_forward":
                    z_in, y_out = args
                    res = SPEC_KERNELS.gelu_pass(z_in.matrix())
                    y_out.data[:] = [v for row in res for v in row]
                elif name == "residual_add_kernel":
                    res_in, z_in, y_out = args
                    res = SPEC_KERNELS.residual_add_pass(res_in.matrix(), z_in.matrix())
                    y_out.data[:] = [v for row in res for v in row]
                elif name == "fused_linear_gelu_kernel":
                    lhs, rhs, bias, out, _in_dim, _out_dim, block, add_bias = args
                    b_vec = bias.data if add_bias else None
                    res = SPEC_KERNELS.pair1_fused(lhs.matrix(), rhs.matrix(), b_vec, block=block)
                    out.data[:] = [v for row in res for v in row]
                elif name == "fused_linear_tanh_gelu_kernel":
                    lhs, rhs, bias, out, _in_dim, _out_dim, block, add_bias = args
                    b_vec = bias.data if add_bias else None
                    res = SPEC_KERNELS.pair1_fused_tanh_neg(lhs.matrix(), rhs.matrix(), b_vec, block=block)
                    out.data[:] = [v for row in res for v in row]
                elif name == "fused_linear_residual_kernel":
                    lhs, rhs, bias, res_in, out, _in_dim, _out_dim, block, add_bias = args
                    b_vec = bias.data if add_bias else None
                    res = SPEC_KERNELS.pair2_fused(res_in.matrix(), lhs.matrix(), rhs.matrix(), b_vec, block=block)
                    out.data[:] = [v for row in res for v in row]
                else:
                    raise AssertionError(f"unexpected kernel {name!r}")

            return _invoke

    fake_torch = types.ModuleType("torch")
    fake_torch.float32 = "float32"
    fake_torch.int32 = "int32"
    fake_torch.empty = lambda shape, device="cuda:0", dtype="float32": _FakeTensor(shape, dtype, device=device)

    fake_triton = types.ModuleType("triton")
    fake_triton.jit = lambda fn=None, **kw: _FakeKernel(fn) if fn is not None else _FakeKernel

    fake_tl = types.ModuleType("triton.language")
    fake_tl.constexpr = lambda value=None: value
    fake_triton.language = fake_tl

    return {
        "torch": fake_torch,
        "triton": fake_triton,
        "triton.language": fake_tl,
    }


def _bump_fp32_ulp(tensor: tensorfile.Tensor, index: int, delta_ulp: int) -> tensorfile.Tensor:
    """Return a copy of `tensor` with element `index` shifted by `delta_ulp` IEEE-754 ULPs."""
    words = list(struct.unpack(f"<{len(tensor.data) // 4}I", tensor.data))
    sign = 1 << 31
    w = words[index]
    ordinal = (sign - w) if (w & sign) else w
    new_ord = ordinal + delta_ulp
    new_w = (sign - new_ord) if new_ord < 0 else new_ord
    words[index] = new_w & 0xFFFFFFFF
    return tensorfile.Tensor(tensor.dtype, tensor.shape, struct.pack(f"<{len(words)}I", *words))


_CPU_REF_CACHE: dict[str, tuple[tensorfile.Tensor, tensorfile.Tensor]] = {}


def _cached_cpu_refs(test: dict) -> tuple[tensorfile.Tensor, tensorfile.Tensor]:
    tid = test["id"]
    if tid not in _CPU_REF_CACHE:
        _CPU_REF_CACHE[tid] = JUDGE.compute_cpu_references(test)
    return _CPU_REF_CACHE[tid]


def _write_valid_bundle(
    bundle_dir: Path,
    batch: dict,
    *,
    request_commit: str = COMMIT,
    overrides: dict[str, dict] | None = None,
) -> None:
    """Write a complete, structurally valid Protocol-1 `agree` bundle for offline judge tests."""
    overrides = overrides or {}
    bundle_dir.mkdir(parents=True, exist_ok=True)
    env_doc = {
        "python": "3.11.9",
        "cuda": "12.6",
        "driver": "560.35.03",
        "nodes": 1,
        "gpus": [{"index": 0, "name": "NVIDIA H800 80GB HBM3", "sm": 90}],
        "versions": {"torch": "2.6.0", "triton": "3.5.1"},
    }
    (bundle_dir / "env.json").write_text(json.dumps(env_doc, indent=2) + "\n", encoding="utf-8")

    manifest_tests = {}
    for test in batch["tests"]:
        tid = test["id"]
        ov = overrides.get(tid, {})
        test_dir = bundle_dir / tid
        test_dir.mkdir(parents=True, exist_ok=True)

        status = ov.get("status", "ok")
        manifest_tests[tid] = status

        orig_cpu, cand_cpu = _cached_cpu_refs(test)
        orig_t = ov.get("original", orig_cpu)
        cand_t = ov.get("candidate", cand_cpu)

        meta = {
            "status": status,
            "repeats": ov.get("repeats", 1),
            "compile_options": ov.get("compile_options", test["launch"]["compile_options"]),
            "platform": ov.get(
                "platform",
                {
                    "devices": [0],
                    "cudaDevP2PAttrNativeAtomicSupported": {},
                    "nvlink": {},
                    "nvshmem_transport": None,
                },
            ),
            "inputs": ov.get(
                "inputs",
                {
                    inp["name"]: {
                        "expected_sha256": inp["sha256"],
                        "sha256": inp["sha256"],
                        "match": True,
                    }
                    for inp in test["inputs"]
                },
            ),
            "outputs": {},
        }

        if status == "ok":
            for side, tensor in (("original", orig_t), ("candidate", cand_t)):
                side_dir = test_dir / side
                side_dir.mkdir(parents=True, exist_ok=True)
                out_path = side_dir / "y.tensor"
                tensorfile.write(out_path, tensor)
                digest = ov.get(f"{side}_digest", tensor.sha256())
                meta["outputs"][f"{side}/y.tensor"] = digest
        if "outputs_override" in ov:
            meta["outputs"] = ov["outputs_override"]

        (test_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    manifest = {
        "batch_id": batch["batch_id"],
        "protocol": batch["protocol"],
        "mode": batch["mode"],
        "request_commit": request_commit,
        "started": "2026-12-20T00:00:00Z",
        "finished": "2026-12-20T00:01:00Z",
        "env_mismatch": [],
        "limits_exceeded": False,
        "tests": manifest_tests,
    }
    (bundle_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (bundle_dir / "DONE").write_text("", encoding="utf-8")


class BatchAndWitnessTest(unittest.TestCase):
    def test_load_batch_and_check_cli(self) -> None:
        batch = run.load_batch(HERE)
        self.assertEqual(batch["protocol"], 1)
        self.assertEqual(batch["batch_id"], "v3-nanogpt-fusion-001")
        self.assertEqual(batch["mode"], "agree")
        self.assertIsNone(batch["supersedes"])
        self.assertEqual(batch["requires"], {"sm": 90, "gpus": 1, "nodes": 1, "env": "triton"})
        self.assertEqual(batch, HARNESS.build_batch())
        self.assertEqual(HARNESS.main(["--check"]), 0)
        self.assertEqual(len(batch["tests"]), 11)

        with tempfile.TemporaryDirectory() as tmp:
            for test in batch["tests"]:
                work = Path(tmp) / test["id"].replace("/", "_")
                work.mkdir(parents=True, exist_ok=True)
                checks = run.write_inputs(test, work)
                self.assertTrue(checks)
                self.assertTrue(all(item["match"] for item in checks.values()))

    def test_exact_check_lean_witness_inputs_and_outputs(self) -> None:
        batch = run.load_batch(HERE)
        by_id = {t["id"]: t for t in batch["tests"]}

        # Verify generated int32 witness tensors match Check.lean / Equiv.lean verbatim.
        t_pair2 = by_id["linear_residual/exact_small"]
        ins = {
            inp["name"]: gen_inputs.generate(inp["dtype"], inp["shape"], inp["gen"])
            for inp in t_pair2["inputs"]
        }
        self.assertEqual(list(struct.iter_unpack("<i", ins["x"].data)), [(1,), (2,), (-1,), (1,)])
        self.assertEqual(list(struct.iter_unpack("<i", ins["w"].data)), [(1,), (-1,), (2,), (1,)])
        self.assertEqual(list(struct.iter_unpack("<i", ins["b"].data)), [(0,), (1,)])
        self.assertEqual(list(struct.iter_unpack("<i", ins["res"].data)), [(5,), (-2,), (3,), (4,)])

        # Pair 1 with bias: [GELU(-1), GELU(5), GELU(-2), 0.0]
        orig, cand = JUDGE.compute_cpu_references(by_id["linear_gelu/exact_small"])
        self.assertEqual(orig.data, cand.data)
        vals = [v for (v,) in struct.iter_unpack("<f", orig.data)]
        expected_p1 = [
            SPEC_KERNELS.exact_gelu(-1.0),
            SPEC_KERNELS.exact_gelu(5.0),
            SPEC_KERNELS.exact_gelu(-2.0),
            0.0,
        ]
        for actual, exp in zip(vals, expected_p1):
            self.assertAlmostEqual(actual, exp, places=6)

        # Pair 1 without bias (padded block=4): [GELU(-1), GELU(4), GELU(-2), GELU(-1)]
        orig, cand = JUDGE.compute_cpu_references(by_id["linear_gelu/nobias_padded"])
        self.assertEqual(orig.data, cand.data)
        vals = [v for (v,) in struct.iter_unpack("<f", orig.data)]
        expected_p1_nb = [
            SPEC_KERNELS.exact_gelu(-1.0),
            SPEC_KERNELS.exact_gelu(4.0),
            SPEC_KERNELS.exact_gelu(-2.0),
            SPEC_KERNELS.exact_gelu(-1.0),
        ]
        for actual, exp in zip(vals, expected_p1_nb):
            self.assertAlmostEqual(actual, exp, places=6)

        # Pair 2 with bias: [[4.0, 3.0], [1.0, 4.0]] exact
        orig, cand = JUDGE.compute_cpu_references(by_id["linear_residual/exact_small"])
        self.assertEqual(orig.data, cand.data)
        self.assertEqual([v for (v,) in struct.iter_unpack("<f", orig.data)], [4.0, 3.0, 1.0, 4.0])

        # Pair 2 without bias (padded block=4): [[4.0, 2.0], [1.0, 3.0]] exact
        orig, cand = JUDGE.compute_cpu_references(by_id["linear_residual/nobias_padded"])
        self.assertEqual(orig.data, cand.data)
        self.assertEqual([v for (v,) in struct.iter_unpack("<f", orig.data)], [4.0, 2.0, 1.0, 3.0])


class SourcePinAndHarnessMockTest(unittest.TestCase):
    def test_verify_pinned_sources_and_tamper_rejection(self) -> None:
        verified = HARNESS.verify_pinned_sources()
        self.assertEqual(verified, HARNESS.PINNED_SOURCES)

        for rel_path in HARNESS.PINNED_SOURCES:
            with self.subTest(tampered=rel_path), tempfile.TemporaryDirectory() as tmp:
                fake_root = Path(tmp)
                for p in HARNESS.PINNED_SOURCES:
                    dst = fake_root / p
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(ROOT / p, dst)
                (fake_root / rel_path).write_bytes((ROOT / rel_path).read_bytes() + b"\n# tampered\n")
                with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                    HARNESS.verify_pinned_sources(root=fake_root)

        with tempfile.TemporaryDirectory() as tmp:
            mod_path = Path(tmp) / "fake_mod.py"
            mod_path.write_text("x = 1\n", encoding="utf-8")
            mod = _load_module("fake_pin_mod", mod_path)
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                HARNESS.verify_pinned_module(mod, "0" * 64, "fake_mod.py")

    def test_harness_rejects_tampered_source_before_launch(self) -> None:
        batch = run.load_batch(HERE)
        test = batch["tests"][0]
        calls = []
        modules = _make_mock_runtime(calls)
        inputs = {
            inp["name"]: _tensorfile_to_fake(gen_inputs.generate(inp["dtype"], inp["shape"], inp["gen"]))
            for inp in test["inputs"]
        }
        outputs = {"y": _FakeTensor(test["outputs"][0]["shape"], "float32")}
        with tempfile.TemporaryDirectory() as tmp:
            fake_root = Path(tmp)
            for p in HARNESS.PINNED_SOURCES:
                dst = fake_root / p
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT / p, dst)
            (fake_root / HARNESS.NANOGPT_FUSION_KERNELS_REL).write_text("# altered\n", encoding="utf-8")
            with patch.dict(sys.modules, modules), patch.object(HARNESS, "ROOT", fake_root):
                with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                    HARNESS.original(inputs, outputs, test["launch"])
                with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                    HARNESS.candidate(inputs, outputs, test["launch"])
        self.assertEqual(calls, [])

    def test_mock_execution_of_all_positive_and_negative_pairs(self) -> None:
        batch = run.load_batch(HERE)
        calls = []
        modules = _make_mock_runtime(calls)
        sentinel_val = struct.unpack("<f", bytes.fromhex("adde c07f".replace(" ", "")))[0]

        with patch.dict(sys.modules, modules):
            for test in batch["tests"]:
                with self.subTest(test=test["id"]):
                    launch = test["launch"]
                    rows, out_dim = launch["rows"], launch["outputs"]
                    inputs_orig = {
                        inp["name"]: _tensorfile_to_fake(
                            gen_inputs.generate(inp["dtype"], inp["shape"], inp["gen"])
                        )
                        for inp in test["inputs"]
                    }
                    inputs_cand = {
                        inp["name"]: _tensorfile_to_fake(
                            gen_inputs.generate(inp["dtype"], inp["shape"], inp["gen"])
                        )
                        for inp in test["inputs"]
                    }
                    out_orig = {"y": _FakeTensor((rows, out_dim), "float32", [sentinel_val] * (rows * out_dim))}
                    out_cand = {"y": _FakeTensor((rows, out_dim), "float32", [sentinel_val] * (rows * out_dim))}

                    calls.clear()
                    HARNESS.original(inputs_orig, out_orig, launch)
                    orig_calls = list(calls)
                    self.assertEqual(len(orig_calls), 2)
                    self.assertEqual(orig_calls[0][0], "_dot")
                    self.assertEqual(orig_calls[0][1], (rows, out_dim))
                    self.assertEqual(orig_calls[0][2]["enable_fp_fusion"], False)
                    expected_pass2 = (
                        "gelu_forward" if launch["pair_kind"] == "linear_gelu" else "residual_add_kernel"
                    )
                    self.assertEqual(orig_calls[1][0], expected_pass2)
                    self.assertEqual(orig_calls[1][1], (rows * out_dim,))
                    self.assertEqual(orig_calls[1][2]["enable_fp_fusion"], False)

                    calls.clear()
                    HARNESS.candidate(inputs_cand, out_cand, launch)
                    cand_calls = list(calls)
                    self.assertEqual(len(cand_calls), 1)
                    expected_cand_kernel = {
                        "fused_linear_gelu": "fused_linear_gelu_kernel",
                        "fused_linear_no_gelu": "_dot",
                        "fused_linear_tanh_gelu": "fused_linear_tanh_gelu_kernel",
                        "fused_linear_residual": "fused_linear_residual_kernel",
                        "fused_linear_no_residual": "_dot",
                    }[launch["candidate_kind"]]
                    self.assertEqual(cand_calls[0][0], expected_cand_kernel)
                    self.assertEqual(cand_calls[0][1], (rows, out_dim))
                    self.assertEqual(cand_calls[0][2]["enable_fp_fusion"], False)

                    orig_tf = _fake_to_tensorfile(out_orig["y"])
                    cand_tf = _fake_to_tensorfile(out_cand["y"])
                    orig_ref, cand_ref = JUDGE.compute_cpu_references(test)
                    self.assertEqual(orig_tf.data, orig_ref.data)
                    self.assertEqual(cand_tf.data, cand_ref.data)
                    self.assertTrue(all(tensorfile.written_mask(orig_tf, HARNESS.OUTPUT_SENTINEL)))
                    self.assertTrue(all(tensorfile.written_mask(cand_tf, HARNESS.OUTPUT_SENTINEL)))

    def test_harness_rejects_launch_drift_and_bad_tensors(self) -> None:
        batch = run.load_batch(HERE)
        test = batch["tests"][0]
        bad_launch = json.loads(json.dumps(test["launch"]))
        bad_launch["compile_options"]["enable_fp_fusion"] = True
        with self.assertRaisesRegex(ValueError, "launch parameters drift"):
            HARNESS.original({}, {}, bad_launch)

        calls = []
        modules = _make_mock_runtime(calls)
        inputs = {
            inp["name"]: _tensorfile_to_fake(gen_inputs.generate(inp["dtype"], inp["shape"], inp["gen"]))
            for inp in test["inputs"]
        }
        wrong_shape_out = {"y": _FakeTensor((3, 2), "float32")}
        with patch.dict(sys.modules, modules):
            with self.assertRaisesRegex(ValueError, "invalid output y"):
                HARNESS.candidate(inputs, wrong_shape_out, test["launch"])


class OfflineJudgeTest(unittest.TestCase):
    def setUp(self) -> None:
        self.batch = run.load_batch(HERE)

    def test_valid_bundle_passes_and_renders_markdown(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp) / "bundle"
            _write_valid_bundle(bundle, self.batch)
            report = JUDGE.judge(bundle, COMMIT)
            self.assertTrue(report["passed"])
            self.assertEqual(report["positive_passed"], 8)
            self.assertEqual(report["positive_total"], 8)
            self.assertEqual(report["negative_killed"], 3)
            self.assertEqual(report["negative_total"], 3)
            self.assertFalse(report["reference_requested"])
            self.assertTrue(report["cpu_reference_checked"])
            self.assertIn("not Lean execution", report["cpu_reference_source"])

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = JUDGE.main([str(bundle), "--request-commit", COMMIT, "--format", "markdown"])
            self.assertEqual(rc, 0)
            md = buf.getvalue()
            self.assertIn("v3-nanogpt-fusion-001", md)
            self.assertIn("negative_mismatch_killed", md)
            self.assertIn("not Lean execution", md)

    def test_every_row_rejects_forbidden_outcome_and_untouched_sentinel(self) -> None:
        for test in self.batch["tests"]:
            tid = test["id"]
            role = test["launch"]["role"]
            out_spec = test["outputs"][0]
            orig_cpu, _cand_cpu = JUDGE.compute_cpu_references(test)

            # 1. Forbidden numerical outcome on EVERY row (tested with check_cpu_ref=False so the
            #    primary original-vs-candidate gate itself is exercised directly, and also with default).
            with self.subTest(row=tid, mode="forbidden_outcome"), tempfile.TemporaryDirectory() as tmp:
                bundle = Path(tmp) / "bundle"
                if role == "positive":
                    # Corrupt candidate by +1.0 on cell 0 -> positive mismatch MUST fail.
                    vals = list(struct.unpack(f"<{len(orig_cpu.data) // 4}f", orig_cpu.data))
                    vals[0] += 1.0
                    bad_cand = tensorfile.Tensor("fp32", orig_cpu.shape, struct.pack(f"<{len(vals)}f", *vals))
                    _write_valid_bundle(bundle, self.batch, overrides={tid: {"candidate": bad_cand}})
                    report_pair_only = JUDGE.judge(bundle, COMMIT, check_cpu_ref=False)
                    self.assertFalse(report_pair_only["passed"])
                    row = next(r for r in report_pair_only["rows"] if r["test"] == tid)
                    self.assertFalse(row["passed"])
                    self.assertEqual(row["classification"], "numerical_mismatch")

                    report_full = JUDGE.judge(bundle, COMMIT, check_cpu_ref=True)
                    self.assertFalse(report_full["passed"])
                else:
                    # Accidental agreement: candidate == original -> negative control MUST fail!
                    _write_valid_bundle(bundle, self.batch, overrides={tid: {"candidate": orig_cpu}})
                    report_pair_only = JUDGE.judge(bundle, COMMIT, check_cpu_ref=False)
                    self.assertFalse(report_pair_only["passed"])
                    row = next(r for r in report_pair_only["rows"] if r["test"] == tid)
                    self.assertFalse(row["passed"])
                    self.assertEqual(row["classification"], "unexpected_agreement")

                    report_full = JUDGE.judge(bundle, COMMIT, check_cpu_ref=True)
                    self.assertFalse(report_full["passed"])

            # 2. Untouched fill sentinel on EVERY row (must fail BOTH positive and negative rows!).
            for side in ("original", "candidate"):
                with self.subTest(row=tid, mode=f"sentinel_untouched_{side}"), tempfile.TemporaryDirectory() as tmp:
                    bundle = Path(tmp) / "bundle"
                    untouched = tensorfile.filled(out_spec["dtype"], out_spec["shape"], out_spec["sentinel"])
                    _write_valid_bundle(bundle, self.batch, overrides={tid: {side: untouched}})
                    report = JUDGE.judge(bundle, COMMIT)
                    self.assertFalse(report["passed"])
                    row = next(r for r in report["rows"] if r["test"] == tid)
                    self.assertFalse(row["passed"])
                    self.assertEqual(row["classification"], "sentinel_untouched")
                    self.assertGreater(row["sentinel_untouched"][side], 0)

    def test_ulp_tolerance_boundaries(self) -> None:
        # exact_0ulp rejects 1 ULP
        with tempfile.TemporaryDirectory() as tmp:
            tid = "linear_residual/exact_small"
            test = next(t for t in self.batch["tests"] if t["id"] == tid)
            orig, _ = JUDGE.compute_cpu_references(test)
            bundle = Path(tmp) / "bundle"
            _write_valid_bundle(bundle, self.batch, overrides={tid: {"candidate": _bump_fp32_ulp(orig, 0, 1)}})
            report = JUDGE.judge(bundle, COMMIT, check_cpu_ref=False)
            self.assertFalse(report["passed"])
            row = next(r for r in report["rows"] if r["test"] == tid)
            self.assertEqual(row["classification"], "numerical_mismatch")

        # fp32_strict_2ulp accepts 2 ULP and rejects 3 ULP
        for delta, expect_pass in ((2, True), (3, False)):
            with self.subTest(policy="fp32_strict_2ulp", delta=delta), tempfile.TemporaryDirectory() as tmp:
                tid = "linear_residual/normal"
                test = next(t for t in self.batch["tests"] if t["id"] == tid)
                orig, _ = JUDGE.compute_cpu_references(test)
                bundle = Path(tmp) / "bundle"
                _write_valid_bundle(bundle, self.batch, overrides={tid: {"candidate": _bump_fp32_ulp(orig, 0, delta)}})
                report = JUDGE.judge(bundle, COMMIT, check_cpu_ref=False)
                self.assertEqual(report["passed"], expect_pass)

        # fp32_strict_4ulp accepts 4 ULP and rejects 5 ULP
        for delta, expect_pass in ((4, True), (5, False)):
            with self.subTest(policy="fp32_strict_4ulp", delta=delta), tempfile.TemporaryDirectory() as tmp:
                tid = "linear_gelu/normal"
                test = next(t for t in self.batch["tests"] if t["id"] == tid)
                orig, _ = JUDGE.compute_cpu_references(test)
                bundle = Path(tmp) / "bundle"
                _write_valid_bundle(bundle, self.batch, overrides={tid: {"candidate": _bump_fp32_ulp(orig, 0, delta)}})
                report = JUDGE.judge(bundle, COMMIT, check_cpu_ref=False)
                self.assertEqual(report["passed"], expect_pass)

    def test_negative_tanh_gelu_kill_thresholds(self) -> None:
        """Pin all three conjuncts (`strict > 0`, `max_abs > 1e-4`, `max_ulp > 100`) of `negative_strict_1e-4_100ulp`."""
        base = {"footprint": 0, "nan_inf": 0, "strict": 1, "max_abs": 2e-4, "max_ulp": 101}
        ok, detail = JUDGE._negative_pair_killed("negative_strict_1e-4_100ulp", base)
        self.assertTrue(ok)
        self.assertIsNone(detail)

        for label, patch_metrics in (
            ("strict_zero", {"strict": 0}),
            ("max_abs_below_threshold", {"max_abs": 5e-5, "max_ulp": 200}),
            ("max_abs_at_boundary", {"max_abs": 1e-4, "max_ulp": 200}),
            ("max_ulp_below_threshold", {"max_abs": 2e-4, "max_ulp": 50}),
            ("max_ulp_at_boundary", {"max_abs": 2e-4, "max_ulp": 100}),
        ):
            with self.subTest(direct=label):
                metrics = {**base, **patch_metrics}
                killed, reason = JUDGE._negative_pair_killed("negative_strict_1e-4_100ulp", metrics)
                self.assertFalse(killed)
                self.assertIsNotNone(reason)
                self.assertIn("negative tanh-GELU", reason)

        # End-to-end bundle check on `linear_gelu/negative_tanh_gelu`:
        # `1e-6` vs `5e-5` triggers `strict > 0` and `max_ulp > 100` while keeping `max_abs <= 1e-4`,
        # so the judge MUST reject it as `unexpected_agreement` (kills weakening to `strict > 0` only).
        with tempfile.TemporaryDirectory() as tmp:
            tid = "linear_gelu/negative_tanh_gelu"
            test = next(t for t in self.batch["tests"] if t["id"] == tid)
            orig, _ = JUDGE.compute_cpu_references(test)
            orig_vals = list(struct.unpack(f"<{len(orig.data) // 4}f", orig.data))
            orig_vals[0] = 1e-6
            cand_vals = list(orig_vals)
            cand_vals[0] = 5e-5
            orig_t = tensorfile.Tensor("fp32", orig.shape, struct.pack(f"<{len(orig_vals)}f", *orig_vals))
            cand_t = tensorfile.Tensor("fp32", orig.shape, struct.pack(f"<{len(cand_vals)}f", *cand_vals))
            pair_metrics = compare.compare(cand_t, orig_t, HARNESS.OUTPUT_SENTINEL)
            self.assertGreater(pair_metrics["strict"], 0)
            self.assertGreater(pair_metrics["max_ulp"], 100)
            self.assertLessEqual(pair_metrics["max_abs"], 1e-4)

            bundle = Path(tmp) / "weak_tanh_bundle"
            _write_valid_bundle(bundle, self.batch, overrides={tid: {"original": orig_t, "candidate": cand_t}})
            report = JUDGE.judge(bundle, COMMIT, check_cpu_ref=False)
            self.assertFalse(report["passed"])
            row = next(r for r in report["rows"] if r["test"] == tid)
            self.assertFalse(row["passed"])
            self.assertEqual(row["classification"], "unexpected_agreement")

    def test_nan_inf_and_non_ok_status_fail_with_exit_1(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tid = "linear_gelu/exact_small"
            bundle = Path(tmp) / "nan_bundle"
            nan_t = tensorfile.Tensor("fp32", (2, 2), struct.pack("<4f", math.nan, 1.0, 2.0, 3.0))
            _write_valid_bundle(bundle, self.batch, overrides={tid: {"candidate": nan_t}})
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = JUDGE.main([str(bundle), "--request-commit", COMMIT])
            self.assertEqual(rc, 1)
            report = json.loads(buf.getvalue())
            row = next(r for r in report["rows"] if r["test"] == tid)
            self.assertEqual(row["classification"], "nan_inf_failure")

        with tempfile.TemporaryDirectory() as tmp:
            tid = "linear_residual/normal"
            bundle = Path(tmp) / "err_bundle"
            _write_valid_bundle(bundle, self.batch, overrides={tid: {"status": "runtime_error"}})
            report = JUDGE.judge(bundle, COMMIT)
            self.assertFalse(report["passed"])
            row = next(r for r in report["rows"] if r["test"] == tid)
            self.assertEqual(row["classification"], "runtime_error")

    def test_external_references_option(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp) / "bundle"
            refs = Path(tmp) / "refs"
            _write_valid_bundle(bundle, self.batch)
            for test in self.batch["tests"]:
                orig_cpu, _ = JUDGE.compute_cpu_references(test)
                out = refs / test["id"] / "y.tensor"
                out.parent.mkdir(parents=True, exist_ok=True)
                tensorfile.write(out, orig_cpu)
            report = JUDGE.judge(bundle, COMMIT, references=refs)
            self.assertTrue(report["passed"])
            self.assertTrue(report["reference_requested"])

            # Removing one reference file must raise BundleError (exit 2)
            (refs / "linear_gelu/exact_small/y.tensor").unlink()
            with self.assertRaises(JUDGE.BundleError):
                JUDGE.judge(bundle, COMMIT, references=refs)

    def test_bundle_errors_exit_2(self) -> None:
        cases = [
            "missing_done",
            "timeout_present",
            "bad_commit",
            "wrong_commit",
            "missing_platform",
            "wrong_compile_options",
            "corrupt_output_digest",
            "wrong_input_hash",
            "wrong_sm",
            "wrong_triton_version",
        ]
        for case in cases:
            with self.subTest(case=case), tempfile.TemporaryDirectory() as tmp:
                bundle = Path(tmp) / "bundle"
                _write_valid_bundle(bundle, self.batch)
                commit_arg = COMMIT
                if case == "missing_done":
                    (bundle / "DONE").unlink()
                elif case == "timeout_present":
                    (bundle / "TIMEOUT").write_text("timed out\n", encoding="utf-8")
                elif case == "bad_commit":
                    commit_arg = "not-a-sha"
                elif case == "wrong_commit":
                    commit_arg = "b" * 40
                elif case == "missing_platform":
                    meta_p = bundle / "linear_gelu/exact_small/meta.json"
                    meta = json.loads(meta_p.read_text(encoding="utf-8"))
                    del meta["platform"]
                    meta_p.write_text(json.dumps(meta), encoding="utf-8")
                elif case == "wrong_compile_options":
                    meta_p = bundle / "linear_gelu/exact_small/meta.json"
                    meta = json.loads(meta_p.read_text(encoding="utf-8"))
                    meta["compile_options"] = {"enable_fp_fusion": True}
                    meta_p.write_text(json.dumps(meta), encoding="utf-8")
                elif case == "corrupt_output_digest":
                    meta_p = bundle / "linear_gelu/exact_small/meta.json"
                    meta = json.loads(meta_p.read_text(encoding="utf-8"))
                    meta["outputs"]["candidate/y.tensor"] = "0" * 64
                    meta_p.write_text(json.dumps(meta), encoding="utf-8")
                elif case == "wrong_input_hash":
                    meta_p = bundle / "linear_gelu/exact_small/meta.json"
                    meta = json.loads(meta_p.read_text(encoding="utf-8"))
                    meta["inputs"]["x"]["sha256"] = "0" * 64
                    meta_p.write_text(json.dumps(meta), encoding="utf-8")
                elif case == "wrong_sm":
                    env_p = bundle / "env.json"
                    env_d = json.loads(env_p.read_text(encoding="utf-8"))
                    env_d["gpus"][0]["sm"] = 80
                    env_p.write_text(json.dumps(env_d), encoding="utf-8")
                elif case == "wrong_triton_version":
                    env_p = bundle / "env.json"
                    env_d = json.loads(env_p.read_text(encoding="utf-8"))
                    env_d["versions"]["triton"] = "3.2.0"
                    env_p.write_text(json.dumps(env_d), encoding="utf-8")

                err_buf = io.StringIO()
                with contextlib.redirect_stderr(err_buf):
                    rc = JUDGE.main([str(bundle), "--request-commit", commit_arg])
                self.assertEqual(rc, 2)
                self.assertIn("invalid evidence:", err_buf.getvalue())


if __name__ == "__main__":
    unittest.main()
