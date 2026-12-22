"""CPU-only unit tests for `tilelang-examples-l71-triton-001` and cross-front-end judge (#2585)."""
from __future__ import annotations

from contextlib import nullcontext
import importlib.util
import json
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from gpurun import run  # noqa: E402
from gpurun.bundle import write_json  # noqa: E402
from interp import gen_inputs, tensorfile  # noqa: E402


def _load_local(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


TRITON_RUNNER = _load_local("test_l71_triton_runner", HERE / "runner.py")
JUDGE = _load_local("test_l71_triton_judge", HERE / "judge.py")
HELPERS = _load_local("test_l71_helpers", HERE / "l71_test_helpers.py")
TL_COMMON = _load_local("test_l71_tl_common", HERE / "tilelang_common.py")
CASES = TRITON_RUNNER.CASES

SHA_TR = "b" * 40
SHA_TL = "a" * 40


class FakeCudaTensor:
    """Minimal CPU tensor stub satisfying `AdamUpdateGridLaunch.update_fn_repaired` and Triton launches."""

    _NEXT_PTR = 4096

    def __init__(self, shape, dtype="float32", device="cuda:0"):
        self.shape = tuple(shape)
        self.dtype = dtype
        self.device = device
        self.layout = "strided"
        self.is_cuda = True
        self.copied_from = None
        self.slice_copies = []
        self.mutated = False
        self._ptr = FakeCudaTensor._NEXT_PTR
        FakeCudaTensor._NEXT_PTR += max(4096, self.numel() * 4 + 256)

    def numel(self):
        total = 1
        for dim in self.shape:
            total *= dim
        return total

    def data_ptr(self):
        return self._ptr

    def is_contiguous(self):
        return True

    def is_neg(self):
        return False

    def contiguous(self):
        return self

    def clone(self):
        return FakeCudaTensor(self.shape, self.dtype, self.device)

    def view(self, *shape):
        if shape == (-1,):
            return FakeCudaTensor((self.numel(),), self.dtype, self.device)
        return FakeCudaTensor(shape, self.dtype, self.device)

    def copy_(self, src):
        self.copied_from = src
        self.mutated = True
        return self

    def to(self, dtype):
        return FakeCudaTensor(self.shape, dtype, self.device)

    def amax(self, dim=-1, keepdim=False):
        return self

    def sum(self, dim=-1, keepdim=False):
        return self

    def __getitem__(self, item):
        if isinstance(item, slice):
            start, stop, step = item.indices(self.shape[0])
            length = max(0, (stop - start + (step - 1)) // step)
            sub = FakeCudaTensor((length, *self.shape[1:]), self.dtype, self.device)
            self.slice_copies.append((item, sub))
            return sub
        if isinstance(item, tuple) and len(item) == 2 and isinstance(item[1], slice):
            r_slice, c_slice = item
            r0, r1, rs = r_slice.indices(self.shape[0])
            c0, c1, cs = c_slice.indices(self.shape[1])
            rows = max(0, (r1 - r0 + (rs - 1)) // rs)
            cols = max(0, (c1 - c0 + (cs - 1)) // cs)
            sub = FakeCudaTensor((rows, cols), self.dtype, self.device)
            self.slice_copies.append((item, sub))
            return sub
        return FakeCudaTensor(self.shape, self.dtype, self.device)

    def __setitem__(self, key, value):
        self.slice_copies.append((key, value))
        self.mutated = True

    def __add__(self, other):
        return FakeCudaTensor(self.shape, self.dtype, self.device)

    def __sub__(self, other):
        return FakeCudaTensor(self.shape, self.dtype, self.device)

    def __mul__(self, other):
        return FakeCudaTensor(self.shape, self.dtype, self.device)

    def __truediv__(self, other):
        return FakeCudaTensor(self.shape, self.dtype, self.device)

    def __rtruediv__(self, other):
        return FakeCudaTensor(self.shape, self.dtype, self.device)

    def __gt__(self, other):
        return FakeCudaTensor(self.shape, "bool", self.device)

    def __ne__(self, other):
        return FakeCudaTensor(self.shape, "bool", self.device)


def make_fake_triton_modules(launches):
    """Build pure-Python `torch`, `triton`, and `triton.language` stubs recording launches."""
    tl = ModuleType("triton.language")
    tl.__file__ = __file__

    class _Constexpr:
        def __init__(self, value=None):
            self.value = value

    tl.constexpr = _Constexpr
    tl.float32 = "float32"
    tl.float64 = "float64"
    tl.bfloat16 = "bfloat16"
    tl.uint64 = "uint64"

    class _Config:
        def __init__(self, kwargs, num_warps=4):
            self.kwargs = kwargs
            self.num_warps = num_warps

    class _JitKernel:
        def __init__(self, fn):
            self._fn = fn
            self.__name__ = fn.__name__

        def __getitem__(self, grid):
            def _launch(*args, **kwargs):
                resolved_grid = grid({"BLOCK_SIZE": 128}) if callable(grid) else grid
                launches.append((self.__name__, resolved_grid, args, kwargs))
                for arg in args:
                    if isinstance(arg, FakeCudaTensor):
                        arg.mutated = True

            return _launch

    triton_mod = ModuleType("triton")
    triton_mod.__file__ = __file__
    triton_mod.language = tl
    triton_mod.Config = _Config
    triton_mod.cdiv = lambda a, b: (a + b - 1) // b
    triton_mod.jit = lambda fn: _JitKernel(fn)
    triton_mod.autotune = lambda **_kw: (lambda fn: fn)

    torch_mod = ModuleType("torch")
    torch_mod.Tensor = FakeCudaTensor
    torch_mod.strided = "strided"
    torch_mod.float32 = "float32"
    torch_mod.bfloat16 = "bfloat16"
    torch_mod.no_grad = lambda: nullcontext()
    torch_mod.cuda = SimpleNamespace(device=lambda _dev: nullcontext(), synchronize=lambda: None)
    torch_mod.empty = lambda shape, dtype="float32", device="cuda:0": FakeCudaTensor(shape, dtype, device)
    torch_mod.zeros_like = lambda t: FakeCudaTensor(t.shape, t.dtype, t.device)
    torch_mod.full_like = lambda t, fill: FakeCudaTensor(t.shape, t.dtype, t.device)
    torch_mod.exp = lambda t: FakeCudaTensor(t.shape, t.dtype, t.device)
    torch_mod.sqrt = lambda t: FakeCudaTensor(t.shape, t.dtype, t.device)
    torch_mod.where = lambda cond, a, b: FakeCudaTensor(a.shape, a.dtype, a.device)

    return {"triton": triton_mod, "triton.language": tl, "torch": torch_mod}


def _pack_constant(dtype: str, shape: list[int], value: float) -> bytes:
    n = tensorfile.count(shape)
    if dtype == "fp32":
        return struct.pack("<f", value) * n
    if dtype == "bf16":
        return gen_inputs.encode_float("bf16", value) * n
    raise ValueError(f"unsupported dtype {dtype}")


class TileLangExamplesL71TritonBatchTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tr_batch = run.load_batch(HERE)
        cls.tr_by_id = {t["id"]: t for t in cls.tr_batch["tests"]}
        cls.tl_batches = {
            family: run.load_batch(HERE.parent / batch_id)
            for family, batch_id in CASES.FAMILY_BATCH_IDS.items()
        }
        cls.tl_by_id = {
            t["id"]: t
            for batch in cls.tl_batches.values()
            for t in batch["tests"]
        }

    def test_manifest_and_byte_identical_inputs_for_all_20_positive_and_5_negative_pairs(self):
        self.assertEqual(self.tr_batch, TRITON_RUNNER.build_batch())
        self.assertEqual(self.tr_batch["batch_id"], "tilelang-examples-l71-triton-001")
        self.assertEqual(self.tr_batch["protocol"], 1)
        self.assertEqual(self.tr_batch["mode"], "compare")
        self.assertEqual(self.tr_batch["requires"], {"sm": 90, "gpus": 1, "nodes": 1, "env": "triton"})
        self.assertEqual(len(self.tr_batch["tests"]), 20)

        proc = subprocess.run(
            [sys.executable, "-B", str(HERE / "runner.py"), "--check"],
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)

        # Verify all 20 positive/variant pairs share byte-identical inputs/outputs and correct per-source batch ID.
        for spec in CASES.PAIRED_CASES:
            tid = spec["id"]
            tr_test = self.tr_by_id[tid]
            tl_test = self.tl_by_id[tid]
            self.assertEqual(tr_test["launch"]["paired_tilelang_batch"], CASES.FAMILY_BATCH_IDS[spec["family"]])
            self.assertEqual(tr_test["inputs"], tl_test["inputs"], f"{tid}: positive input SHA-256 mismatch")
            self.assertEqual(tr_test["outputs"], tl_test["outputs"], f"{tid}: positive output spec mismatch")
            if spec["family"] == "fused_layernorm":
                self.assertEqual(tr_test["launch"]["compile_options"], {"enable_fp_fusion": False})

        # Verify all 5 expected-to-disagree negative-control cross-front-end pairs share byte-identical inputs/outputs!
        self.assertEqual(len(CASES.NEGATIVE_XFE_PAIRS), 5)
        for neg_pair in CASES.NEGATIVE_XFE_PAIRS:
            tl_test = self.tl_by_id[neg_pair["tilelang_case_id"]]
            tr_test = self.tr_by_id[neg_pair["triton_case_id"]]
            self.assertEqual(
                tl_test["inputs"],
                tr_test["inputs"],
                f"{neg_pair['id']}: negative control input SHA-256 mismatch",
            )
            self.assertEqual(
                tl_test["outputs"],
                tr_test["outputs"],
                f"{neg_pair['id']}: negative control output spec mismatch",
            )

    def test_all_20_paired_cases_execute_on_cpu_stubs(self):
        dtype_map = {"fp32": "float32", "bf16": "bfloat16"}
        for spec in CASES.PAIRED_CASES:
            test = self.tr_by_id[spec["id"]]
            launches = []
            fake = make_fake_triton_modules(launches)
            inputs = {
                inp["name"]: FakeCudaTensor(inp["shape"], dtype_map[inp["dtype"]])
                for inp in test["inputs"]
            }
            outputs = {
                out["name"]: FakeCudaTensor(out["shape"], dtype_map[out["dtype"]])
                for out in test["outputs"]
            }
            ref_outputs = {
                out["name"]: FakeCudaTensor(out["shape"], dtype_map[out["dtype"]])
                for out in test["outputs"]
            }

            with self.subTest(case=spec["id"]), patch.dict(sys.modules, fake):
                TRITON_RUNNER.run(inputs, outputs, test["launch"])
                TRITON_RUNNER.reference(inputs, ref_outputs, test["launch"])

            self.assertEqual(len(launches), 1, f"{spec['id']} expected exactly 1 Triton launch")
            kernel_name, _grid, args, kwargs = launches[0]
            if spec["family"] == "adam_update":
                self.assertFalse(inputs["p"].mutated, f"{spec['id']} mutated input p")
                self.assertFalse(inputs["exp_avg"].mutated, f"{spec['id']} mutated input exp_avg")
                self.assertIn(kernel_name, ("update_fn_kernel", "commuted_update"))
            if spec["family"] == "fused_layernorm":
                self.assertEqual(kwargs.get("enable_fp_fusion"), False)
                self.assertEqual(len(args), 7)
                self.assertEqual(args[4], spec["params"]["n"])
                self.assertEqual(args[5], spec["params"]["s"])
                self.assertEqual(args[6], spec["params"]["eps"])
            for out_spec in test["outputs"]:
                self.assertIsNotNone(ref_outputs[out_spec["name"]].copied_from)

    def test_rejects_launch_drift_and_unknown_case(self):
        sample = self.tr_by_id["flat_vector_add/flat_vector_add/normal"]["launch"]
        with self.assertRaisesRegex(ValueError, "launch parameters drift"):
            TRITON_RUNNER.run({}, {}, {**sample, "source_sha256": "0" * 64})
        with self.assertRaisesRegex(ValueError, "unknown Triton paired case_id"):
            TRITON_RUNNER.run({}, {}, {"case_id": "flat_vector_add/flat_vector_sub/normal"})

    def _build_triton_bundle(self, raw: Path, overrides: dict | None = None):
        overrides = overrides or {}
        statuses = {}
        for test in self.tr_batch["tests"]:
            tid = test["id"]
            override = overrides.get(tid)
            status = override[0] if override is not None else "ok"
            statuses[tid] = status
            test_dir = raw / tid
            test_dir.mkdir(parents=True)
            inputs_meta = {
                inp["name"]: {"match": True, "sha256": inp["sha256"], "expected_sha256": inp["sha256"]}
                for inp in test["inputs"]
            }
            meta = {
                "status": status,
                "inputs": inputs_meta,
                "outputs": {},
                "repeats": 1,
                "platform": {
                    "devices": [0],
                    "cudaDevP2PAttrNativeAtomicSupported": {},
                    "nvlink": {},
                    "nvshmem_transport": None,
                },
            }
            if "compile_options" in test["launch"]:
                meta["compile_options"] = test["launch"]["compile_options"]
            if status == "ok":
                out_val, ref_val = (override[1], override[2]) if override is not None else (123.5, 123.5)
                for out_spec in test["outputs"]:
                    name = out_spec["name"]
                    # Keep exp_avg_out at 1.5 to align with `build_synthetic_tilelang_bundle` non-disagree ref.
                    default_val = 1.5 if (override is None and name == "exp_avg_out") else None
                    for kind, val in (("out", default_val or out_val), ("ref", default_val or ref_val)):
                        rel = f"{kind}/{name}.tensor"
                        (test_dir / kind).mkdir(exist_ok=True)
                        if val == "sentinel":
                            t = tensorfile.filled(out_spec["dtype"], out_spec["shape"], out_spec["sentinel"])
                        else:
                            t = tensorfile.Tensor(
                                out_spec["dtype"],
                                tuple(out_spec["shape"]),
                                _pack_constant(out_spec["dtype"], out_spec["shape"], float(val)),
                            )
                        meta["outputs"][rel] = tensorfile.write(test_dir / rel, t)
            elif status == "runtime_error":
                meta["exit_code"] = 1
                (test_dir / "stderr.log").write_text("RuntimeError: synthetic failure\n", encoding="utf-8")
            write_json(test_dir / "meta.json", meta)

        write_json(
            raw / "manifest.json",
            {
                "batch_id": self.tr_batch["batch_id"],
                "protocol": 1,
                "mode": "compare",
                "request_commit": SHA_TR,
                "limits_exceeded": False,
                "env_mismatch": False,
                "tests": statuses,
            },
        )
        write_json(
            raw / "env.json",
            {
                "gpus": [{"index": 0, "sm": 90, "name": "H800"}],
                "nodes": 1,
                "versions": {"triton": CASES.TRITON_PIN},
            },
        )
        (raw / "DONE").write_text("ok\n", encoding="utf-8")

    def _build_all_tilelang_bundles(self, root_dir: Path, overrides_by_case: dict | None = None) -> dict[str, Path]:
        overrides_by_case = overrides_by_case or {}
        paths = {}
        for family, batch in self.tl_batches.items():
            tl_raw = root_dir / batch["batch_id"]
            # Default positive outputs/refs match Triton's 123.5 (and 1.5 for exp_avg_out);
            # negative controls use `neg_expected` vs positive ref `const_ref` (123.5 / 1.5).
            fam_overrides = {}
            for test in batch["tests"]:
                tid = test["id"]
                if tid in overrides_by_case:
                    fam_overrides[tid] = overrides_by_case[tid]
                elif CASES.CASE_BY_ID[tid]["control_kind"] != "negative":
                    fam_overrides[tid] = ("ok", "const_ref", "const_ref") if family == "adam_update" else ("ok", 123.5, 123.5)
            # For adam_update positive cases, keep p_out=123.5, exp_avg_out=1.5 matching Triton!
            HELPERS.build_synthetic_tilelang_bundle(
                tl_raw,
                batch,
                CASES,
                TL_COMMON.COMPILE_ERROR_TAG,
                SHA_TL,
                overrides=fam_overrides,
            )
            if family == "adam_update":
                # Patch positive adam_update cases so p_out=123.5 and exp_avg_out=1.5 match Triton.
                for test in batch["tests"]:
                    tid = test["id"]
                    if tid in overrides_by_case or CASES.CASE_BY_ID[tid]["control_kind"] == "negative":
                        continue
                    tdir = tl_raw / tid
                    meta = json.loads((tdir / "meta.json").read_text(encoding="utf-8"))
                    for out_spec in test["outputs"]:
                        name = out_spec["name"]
                        val = 123.5 if name == "p_out" else 1.5
                        for kind in ("out", "ref"):
                            rel = f"{kind}/{name}.tensor"
                            t = tensorfile.Tensor(
                                out_spec["dtype"],
                                tuple(out_spec["shape"]),
                                _pack_constant(out_spec["dtype"], out_spec["shape"], val),
                            )
                            meta["outputs"][rel] = tensorfile.write(tdir / rel, t)
                    write_json(tdir / "meta.json", meta)
            paths[family] = tl_raw
        return paths

    def test_cross_frontend_single_bundle_and_all_five_bundles_with_negative_controls(self):
        """Negative control pairs report expected disagreement and are NOT counted as positive agreement."""
        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            tr_raw = tmp_path / "triton"
            self._build_triton_bundle(tr_raw)
            tl_paths = self._build_all_tilelang_bundles(
                tmp_path,
                overrides_by_case={"float_dtype_softmax/stable_softmax_fp32/normal": ("ok", 123.5001, 123.5)},
            )

            # 1. Single-bundle Triton compare mode (20 cases).
            tr_report = JUDGE.judge_triton(tr_raw, SHA_TR)
            self.assertTrue(tr_report["all_passed"])
            self.assertEqual(tr_report["total_cases"], 20)
            self.assertEqual(tr_report["counts"]["match_bit_identical"], 20)

            # 2. Single per-source TileLang bundle vs Triton bundle (4 positive/variant + 1 negative = 5 pairs).
            fv_report = JUDGE.judge_cross_frontend(tr_raw, SHA_TR, tl_paths["flat_vector_add"], SHA_TL)
            self.assertTrue(fv_report["all_passed"])
            self.assertEqual(fv_report["total_pairs"], 5)
            self.assertEqual(fv_report["positive_pairs"], 4)
            self.assertEqual(fv_report["negative_pairs"], 1)
            self.assertEqual(fv_report["agree_count"], 4)
            self.assertEqual(fv_report["expected_disagreement_count"], 1)
            self.assertEqual(fv_report["counts"]["agree_bit_identical"], 4)
            self.assertEqual(fv_report["counts"]["expected_negative_disagreement"], 1)
            fv_by_id = {r["id"]: r for r in fv_report["rows"]}
            neg_row = fv_by_id["flat_vector_add/flat_vector_sub_vs_flat_vector_add/normal"]
            self.assertEqual(neg_row["classification"], "expected_negative_disagreement")
            self.assertFalse(neg_row["tilelang_vs_triton"]["out"]["passed"])
            self.assertTrue(neg_row["vs_negative_expected"]["out"]["passed"])

            # Verify per-source judge.py --triton-bundle CLI also produces the same passing 5-pair verdict.
            per_source_judge = HERE.parent / "tilelang-l71-flat-vector-add-001" / "judge.py"
            proc_single = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(per_source_judge),
                    str(tl_paths["flat_vector_add"]),
                    "--request-commit",
                    SHA_TL,
                    "--triton-bundle",
                    str(tr_raw),
                    "--triton-request-commit",
                    SHA_TR,
                    "--format",
                    "markdown",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc_single.returncode, 0, proc_single.stderr)
            self.assertIn("Positive/variant agreed: 4 / 4", proc_single.stdout)
            self.assertIn("Negative controls expected disagreement (not counted as agreement): 1 / 1", proc_single.stdout)

            # 3. All 5 per-source TileLang bundles together vs Triton bundle (20 positive/variant + 5 negative = 25 pairs).
            all_tl = [tl_paths[f] for f in CASES.FAMILY_ORDER]
            full_report = JUDGE.judge_cross_frontend(tr_raw, SHA_TR, all_tl, SHA_TL)
            self.assertTrue(full_report["all_passed"])
            self.assertTrue(full_report["all_positive_agreed"])
            self.assertTrue(full_report["all_negative_disagreed"])
            self.assertEqual(full_report["total_pairs"], 25)
            self.assertEqual(full_report["positive_pairs"], 20)
            self.assertEqual(full_report["negative_pairs"], 5)
            self.assertEqual(full_report["agree_count"], 20)
            self.assertEqual(full_report["expected_disagreement_count"], 5)
            self.assertEqual(full_report["counts"]["agree_bit_identical"], 19)
            self.assertEqual(full_report["counts"]["agree_within_tolerance"], 1)
            self.assertEqual(full_report["counts"]["expected_negative_disagreement"], 5)

            cli_cmd = [
                sys.executable,
                "-B",
                str(HERE / "judge.py"),
                str(tr_raw),
                "--request-commit",
                SHA_TR,
                "--tilelang-request-commit",
                SHA_TL,
                "--format",
                "markdown",
            ]
            for path in all_tl:
                cli_cmd.extend(["--tilelang-bundle", str(path)])
            proc_all = subprocess.run(cli_cmd, capture_output=True, text=True)
            self.assertEqual(proc_all.returncode, 0, proc_all.stderr)
            self.assertIn("Positive/variant agreed: 20 / 20", proc_all.stdout)
            self.assertIn("Negative controls expected disagreement (not counted as agreement): 5 / 5", proc_all.stdout)

    def test_cross_frontend_fails_when_negative_control_unexpectedly_agrees_with_triton(self):
        """Replacing a negative control's TileLang output with Triton's positive output MUST fail the judge."""
        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            tr_raw = tmp_path / "triton"
            self._build_triton_bundle(tr_raw)
            tl_paths = self._build_all_tilelang_bundles(
                tmp_path,
                overrides_by_case={
                    # Mutated TileLang `flat_vector_sub` unexpectedly returns positive 123.5 matching Triton!
                    "flat_vector_add/flat_vector_sub/normal": ("ok", 123.5, 123.5),
                    # Mutated TileLang `float_sub` returns arbitrary garbage not matching `x - y`.
                    "float_dtype_add/float_sub/normal": ("ok", -999.0, 123.5),
                },
            )
            report = JUDGE.judge_cross_frontend(
                tr_raw,
                SHA_TR,
                [tl_paths["flat_vector_add"], tl_paths["float_dtype_add"]],
                SHA_TL,
            )
            self.assertFalse(report["all_passed"])
            self.assertFalse(report["all_negative_disagreed"])
            self.assertEqual(report["agree_count"], 8)
            self.assertEqual(report["expected_disagreement_count"], 0)
            by_id = {r["id"]: r["classification"] for r in report["rows"]}
            self.assertEqual(
                by_id["flat_vector_add/flat_vector_sub_vs_flat_vector_add/normal"],
                "unexpected_negative_agreement",
            )
            self.assertEqual(
                by_id["float_dtype_add/float_sub_vs_float_add/normal"],
                "negative_output_mismatch",
            )

            proc = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(HERE / "judge.py"),
                    str(tr_raw),
                    "--request-commit",
                    SHA_TR,
                    "--tilelang-bundle",
                    str(tl_paths["flat_vector_add"]),
                    "--tilelang-request-commit",
                    SHA_TL,
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 1)

    def test_cross_frontend_classifies_positive_failures_and_rejects_invalid_bundles(self):
        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            tr_raw = tmp_path / "triton"
            self._build_triton_bundle(
                tr_raw,
                overrides={"flat_vector_add/flat_vector_add/normal": ("runtime_error", None, None)},
            )
            tl_paths = self._build_all_tilelang_bundles(
                tmp_path,
                overrides_by_case={
                    "fused_layernorm/fused_layernorm/normal": ("compile_error", None, None),
                    "float_dtype_add/float_add/normal": ("ok", 123.5, 9.0),
                    "float_dtype_add/float_add_commuted/normal": ("ok", 9.0, 123.5),
                    "float_dtype_softmax/reciprocal_softmax_fp32/normal": ("ok", "sentinel", 123.5),
                },
            )
            all_tl = [tl_paths[f] for f in CASES.FAMILY_ORDER]
            report = JUDGE.judge_cross_frontend(tr_raw, SHA_TR, all_tl, SHA_TL)
            self.assertFalse(report["all_passed"])
            by_id = {row["id"]: row["classification"] for row in report["rows"]}
            self.assertEqual(by_id["flat_vector_add/flat_vector_add/normal"], "triton_failed")
            self.assertEqual(by_id["flat_vector_add/flat_vector_sub_vs_flat_vector_add/normal"], "triton_failed")
            self.assertEqual(by_id["fused_layernorm/fused_layernorm/normal"], "tilelang_compile_rejected")
            self.assertEqual(by_id["float_dtype_add/float_add/normal"], "reference_drift")
            self.assertEqual(by_id["float_dtype_add/float_add_commuted/normal"], "numerical_mismatch")
            self.assertEqual(by_id["float_dtype_softmax/reciprocal_softmax_fp32/normal"], "footprint_mismatch")

            # Duplicate TileLang bundle rejected with exit 2.
            proc_dup = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(HERE / "judge.py"),
                    str(tr_raw),
                    "--request-commit",
                    SHA_TR,
                    "--tilelang-bundle",
                    str(tl_paths["float_dtype_add"]),
                    "--tilelang-bundle",
                    str(tl_paths["float_dtype_add"]),
                    "--tilelang-request-commit",
                    SHA_TL,
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc_dup.returncode, 2)

            (tr_raw / "DONE").unlink()
            proc_bad = subprocess.run(
                [sys.executable, "-B", str(HERE / "judge.py"), str(tr_raw), "--request-commit", SHA_TR],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc_bad.returncode, 2)


if __name__ == "__main__":
    unittest.main()
