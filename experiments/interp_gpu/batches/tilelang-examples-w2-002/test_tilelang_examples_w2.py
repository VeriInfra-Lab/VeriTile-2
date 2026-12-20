"""CPU-only unit tests for `tilelang-examples-w2-002` (Issue #235 / #2372 Wave 2).

Covers:
1. Protocol 1 `batch.json` freshness, schema, source SHA-256 pinning, compile_options,
   3-branch `guarded_logsumexp` coverage, and `gpurun.run.load_batch` compatibility.
2. Runner dispatch, source-tamper rejection, launch-drift rejection, and
   `TileLangCompileError` exit-code mapping (`COMPILE_ERROR_EXIT == 3`).
3. Tier-A F1 Lean-tied concrete output-value witness checks executing
   `cases.torch_reference` and `cases.negative_expected_values` directly against every
   concrete closed Lean witness across K-L.3 (`reduce/Check.lean`, `equiv/Check.lean`),
   K-L.4 (`softmax/Check.lean`, `equiv/Check.lean`), and K-L.5 (`logsumexp/Check.lean`,
   `welford/Check.lean`).
4. Tier-A F2 forbidden-outcome judge tests looping over ALL 35/35 entries in
   `batch["tests"]` (including every output tensor of multi-output Welford), plus
   forced-positive checks for every negative control (`unexpected_positive_match`),
   corrupted-output checks (`numerical_mismatch` / `negative_output_mismatch`),
   footprint sentinel leak checks, and CLI JSON/Markdown rendering.
"""
from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import io
import json
import math
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory
import types
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from gpurun import run as gpurun_run  # noqa: E402
from gpurun.bundle import write_json  # noqa: E402
from interp import compare as interp_compare, gen_inputs, tensorfile  # noqa: E402


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


RUNNER = _load("tilelang_examples_w2_001_runner_test", HERE / "runner.py")
JUDGE = _load("tilelang_examples_w2_001_judge_test", HERE / "judge.py")
CASES = RUNNER.CASES

SHA = "b" * 40


def _to_fp32(v: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(v)))[0]


def _to_bf16(v: float) -> float:
    bits = struct.unpack("<I", struct.pack("<f", float(v)))[0]
    if (bits & 0x7F800000) == 0x7F800000:
        top = bits & 0xFFFF0000
        if (bits & 0x007FFFFF) != 0 and (top & 0x007F0000) == 0:
            top |= 0x00010000
        return struct.unpack("<f", struct.pack("<I", top))[0]
    rounding_bias = 0x7FFF + ((bits >> 16) & 1)
    rounded = (bits + rounding_bias) & 0xFFFF0000
    return struct.unpack("<f", struct.pack("<I", rounded))[0]


def _cast(v: float, dtype: str) -> float:
    if dtype == "float32":
        return _to_fp32(v)
    if dtype == "bfloat16":
        return _to_bf16(v)
    raise ValueError(f"unsupported dtype {dtype!r}")


def _pack_constant(dtype: str, shape: list[int], value: float) -> bytes:
    n = tensorfile.count(shape)
    if dtype == "fp32":
        return struct.pack("<f", float(value)) * n
    if dtype == "bf16":
        return gen_inputs.encode_float("bf16", float(value)) * n
    raise ValueError(f"unsupported dtype {dtype!r}")


def _pack_values(dtype: str, values: list[float]) -> bytes:
    if dtype == "fp32":
        return b"".join(struct.pack("<f", float(v)) for v in values)
    if dtype == "bf16":
        return b"".join(gen_inputs.encode_float("bf16", float(v)) for v in values)
    raise ValueError(f"unsupported dtype {dtype!r}")


class NumericTensor:
    """Minimal stdlib 1D/2D tensor for executing `cases.torch_reference` without PyTorch."""

    def __init__(self, rows_or_flat, shape=None, dtype: str = "float32"):
        if shape is None:
            if isinstance(rows_or_flat[0], (list, tuple)):
                m = len(rows_or_flat)
                n = len(rows_or_flat[0])
                flat = [v for row in rows_or_flat for v in row]
                self.shape = (m, n)
            else:
                flat = list(rows_or_flat)
                self.shape = (len(flat),)
        else:
            self.shape = tuple(shape)
            flat = list(rows_or_flat)
        self.dtype = dtype
        self.data = [_cast(v, dtype) for v in flat]

    def to(self, dtype: str) -> NumericTensor:
        return NumericTensor(self.data, shape=self.shape, dtype=dtype)

    def copy_(self, other: NumericTensor) -> NumericTensor:
        if self.shape != other.shape:
            raise ValueError(f"shape mismatch in copy_: {self.shape} vs {other.shape}")
        self.data = [_cast(v, self.dtype) for v in other.data]
        return self

    def __getitem__(self, key):
        if not (isinstance(key, tuple) and len(key) == 2 and len(self.shape) == 2):
            raise TypeError(f"unsupported slice {key!r}")
        r_slice, c_slice = key
        m, n = self.shape
        r_idx = range(*r_slice.indices(m))
        c_idx = range(*c_slice.indices(n))
        out = [self.data[r * n + c] for r in r_idx for c in c_idx]
        return NumericTensor(out, shape=(len(r_idx), len(c_idx)), dtype=self.dtype)

    def unsqueeze(self, dim: int) -> NumericTensor:
        if dim == 1 and len(self.shape) == 1:
            return NumericTensor(self.data, shape=(self.shape[0], 1), dtype=self.dtype)
        raise ValueError(f"unsupported unsqueeze dim {dim} for shape {self.shape}")

    def _rows(self) -> list[list[float]]:
        m, n = self.shape
        return [self.data[r * n : (r + 1) * n] for r in range(m)]

    def sum(self, dim: int = 1) -> NumericTensor:
        if dim != 1 or len(self.shape) != 2:
            raise ValueError("expected 2D sum(dim=1)")
        vals = [sum(row) for row in self._rows()]
        return NumericTensor(vals, shape=(self.shape[0],), dtype=self.dtype)

    def amax(self, dim: int = 1) -> NumericTensor:
        if dim != 1 or len(self.shape) != 2:
            raise ValueError("expected 2D amax(dim=1)")
        vals = []
        for row in self._rows():
            if any(math.isnan(v) for v in row):
                vals.append(float("nan"))
            else:
                vals.append(max(row))
        return NumericTensor(vals, shape=(self.shape[0],), dtype=self.dtype)

    def mean(self, dim: int = 1) -> NumericTensor:
        if dim != 1 or len(self.shape) != 2:
            raise ValueError("expected 2D mean(dim=1)")
        n = float(self.shape[1])
        vals = [sum(row) / n for row in self._rows()]
        return NumericTensor(vals, shape=(self.shape[0],), dtype=self.dtype)

    def __sub__(self, other: NumericTensor) -> NumericTensor:
        if len(self.shape) == 2 and other.shape == (self.shape[0], 1):
            m, n = self.shape
            vals = [self.data[r * n + c] - other.data[r] for r in range(m) for c in range(n)]
            return NumericTensor(vals, shape=self.shape, dtype=self.dtype)
        raise ValueError(f"unsupported sub shapes {self.shape} - {other.shape}")

    def __mul__(self, other: NumericTensor) -> NumericTensor:
        if self.shape != other.shape:
            raise ValueError(f"unsupported mul shapes {self.shape} * {other.shape}")
        return NumericTensor(
            [a * b for a, b in zip(self.data, other.data)], shape=self.shape, dtype=self.dtype
        )

    def __truediv__(self, scalar: float) -> NumericTensor:
        return NumericTensor([a / float(scalar) for a in self.data], shape=self.shape, dtype=self.dtype)

    def tolist(self):
        if len(self.shape) == 1:
            return list(self.data)
        return self._rows()


def _make_fake_torch() -> types.ModuleType:
    mod = types.ModuleType("torch")
    mod.float32 = "float32"
    mod.bfloat16 = "bfloat16"

    def softmax(x: NumericTensor, dim: int = 1) -> NumericTensor:
        if dim != 1 or len(x.shape) != 2:
            raise ValueError("expected 2D softmax(dim=1)")
        out = []
        for row in x._rows():
            rm = max(row)
            exps = [math.exp(v - rm) for v in row]
            tot = sum(exps)
            out.extend(e / tot for e in exps)
        return NumericTensor(out, shape=x.shape, dtype="float32")

    def logsumexp(x: NumericTensor, dim: int = 1) -> NumericTensor:
        if dim != 1 or len(x.shape) != 2:
            raise ValueError("expected 2D logsumexp(dim=1)")
        out = []
        for row in x._rows():
            rm = max(row)
            s = sum(math.exp(v - rm) for v in row)
            out.append(rm + math.log(s))
        return NumericTensor(out, shape=(x.shape[0],), dtype="float32")

    mod.softmax = softmax
    mod.logsumexp = logsumexp
    return mod


def _eval_torch_ref_for_test(test: dict, spec: dict) -> dict[str, tensorfile.Tensor]:
    """Run `cases.torch_reference` on real `gen_inputs` tensors using stdlib `FakeTorch`."""
    fake_torch = _make_fake_torch()
    dtype_map = {"fp32": "float32", "bf16": "bfloat16"}
    inputs = {}
    for inp in test["inputs"]:
        t = gen_inputs.generate(inp["dtype"], inp["shape"], inp["gen"])
        vals = list(interp_compare.decode(t)[0])
        inputs[inp["name"]] = NumericTensor(vals, shape=inp["shape"], dtype=dtype_map[inp["dtype"]])
    outputs = {}
    for out_spec in test["outputs"]:
        n = tensorfile.count(out_spec["shape"])
        outputs[out_spec["name"]] = NumericTensor(
            [0.0] * n, shape=out_spec["shape"], dtype=dtype_map[out_spec["dtype"]]
        )
    with patch.dict(sys.modules, {"torch": fake_torch}):
        CASES.torch_reference(inputs, outputs, spec)
    return {
        out_spec["name"]: tensorfile.Tensor(
            out_spec["dtype"],
            tuple(out_spec["shape"]),
            _pack_values(out_spec["dtype"], outputs[out_spec["name"]].data),
        )
        for out_spec in test["outputs"]
    }


def _fake_platform() -> dict:
    return {
        "devices": [0],
        "cudaDevP2PAttrNativeAtomicSupported": {},
        "nvlink": {},
        "nvshmem_transport": None,
    }


def _fake_env() -> dict:
    return {
        "gpus": [{"sm": 90}],
        "versions": {"tilelang": "0.1+git35850c0"},
    }


class Wave2BatchManifestTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.batch = RUNNER.build_batch()
        cls.on_disk = gpurun_run.load_batch(HERE)

    def test_batch_json_matches_builder_and_protocol(self):
        self.assertEqual(self.on_disk, self.batch)
        self.assertEqual(self.batch["protocol"], 1)
        self.assertEqual(self.batch["batch_id"], "tilelang-examples-w2-002")
        self.assertEqual(self.batch["supersedes"], "tilelang-examples-w2-001")
        self.assertEqual(self.batch["mode"], "compare")
        self.assertEqual(
            self.batch["requires"],
            {"sm": 90, "gpus": 1, "nodes": 1, "env": "tilelang"},
        )
        self.assertEqual(len(self.batch["tests"]), 35)
        self.assertEqual(len(CASES.PAIRED_CASES), 28)
        by_id = {t["id"]: t for t in self.batch["tests"]}
        self.assertEqual(by_id["reduce/row_wise_max/special"]["launch"].get("model_scope"), "out_of_model_scope")
        for tid in CASES.STATED_COMPILE_REFUSAL_CASE_IDS:
            self.assertEqual(by_id[tid]["launch"].get("stated_boundary"), "compile_refusal_candidate")

    def test_all_18_wave2_tilelang_kernels_covered_and_fast_math_disabled(self):
        ops = {test["launch"]["op"] for test in self.batch["tests"]}
        expected_ops = {
            # K-L.3 (5 kernels)
            "row_wise_sum",
            "row_wise_sum_reversed",
            "row_wise_max",
            "row_wise_max_inlined",
            "row_wise_sum_wrong_axis",
            # K-L.4 (4 kernels)
            "naive_softmax",
            "stable_softmax",
            "batch_softmax",
            "online_softmax",
            # K-L.5 logsumexp (5 kernels)
            "direct_logsumexp",
            "stable_logsumexp",
            "guarded_logsumexp",
            "logsumexp_missing_max",
            "logsumexp_wrong_reduce",
            # K-L.5 welford (4 kernels)
            "welford_online",
            "welford_twopass",
            "welford_online_sq_delta",
            "welford_online_reset_in_loop",
        }
        self.assertEqual(ops, expected_ops)
        for test in self.batch["tests"]:
            self.assertEqual(test["launch"]["compile_options"], {"tl.enable_fast_math": False})

    def test_source_pins_match_repo_files(self):
        self.assertEqual(len(CASES.SOURCE_PINS), 10)
        for rel_path, expected in CASES.SOURCE_PINS.items():
            resolved = CASES.verify_pinned_source(rel_path, expected)
            self.assertEqual(hashlib.sha256(resolved.read_bytes()).hexdigest(), expected)

    def test_guarded_logsumexp_boundary_hits_all_three_branches(self):
        test = next(t for t in self.batch["tests"] if t["id"] == "logsumexp/guarded_logsumexp/boundary")
        inp, = test["inputs"]
        t = gen_inputs.generate(inp["dtype"], inp["shape"], inp["gen"])
        vals = interp_compare.decode(t)[0]
        m, n = inp["shape"]
        branches = set()
        for r in range(m):
            row = vals[r * n : (r + 1) * n]
            rm = max(row)
            s = sum(math.exp(x - rm) for x in row)
            p = s * math.exp(rm)
            if 0.5 <= p <= 2.0:
                branches.add("keep")
            elif 0.5 < abs(rm) <= 80.0:
                branches.add("simplify")
            else:
                branches.add("fallback")
        self.assertEqual(branches, {"keep", "simplify", "fallback"})

    def test_runner_rejects_tampered_source_and_launch_drift(self):
        spec = CASES.WAVE2_CASES[0]
        bad_launch = dict(RUNNER.expected_launch(spec), b=999)
        with self.assertRaises(ValueError):
            RUNNER.run({}, {}, bad_launch)

        with TemporaryDirectory() as tmp:
            fake_root = Path(tmp)
            target = fake_root / CASES.REDUCE_TL
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text("# tampered\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                CASES.verify_pinned_source(CASES.REDUCE_TL, root=fake_root)

    def test_compile_error_maps_to_gpurun_compile_exit(self):
        err = RUNNER.TileLangCompileError("TileLang compile/lowering failed for test")
        kind = type(err)
        self.assertIn("compil", (kind.__module__ + kind.__name__).lower())
        with self.assertRaises(RUNNER.TileLangCompileError) as ctx:
            class _Boom:
                @staticmethod
                def compile(*_args):
                    raise RuntimeError("lowering rejected dim=0")

            RUNNER._compile_eager(_Boom, 1, label="reduce/row_wise_sum_wrong_axis/normal")
        self.assertIn(RUNNER.COMPILE_ERROR_TAG, f"TileLangCompileError: {ctx.exception}")

    def test_execute_case_dispatches_all_18_tilelang_kernels(self):
        """Exercise every TileLang dispatch arm in `runner.execute_case` with a stubbed TileLang/Torch."""
        seen_ops = []

        class _StubTensor:
            def __init__(self, shape, dtype="float32"):
                self.shape = tuple(shape)
                self.dtype = dtype
                self.device = "cuda:0"
                self.copied = False

            def copy_(self, _src):
                self.copied = True
                return self

        class _PassConfigKey:
            TL_ENABLE_FAST_MATH = "tl.enable_fast_math"

        def _jit(pass_configs=None):
            def _wrap(fn):
                class _EagerJit:
                    __name__ = fn.__name__

                    @staticmethod
                    def compile(*compile_args):
                        assert pass_configs == {"tl.enable_fast_math": False}
                        seen_ops.append((fn.__name__, len(compile_args)))

                        def _run(*_run_args):
                            return _StubTensor((1,))

                        return _run

                return _EagerJit()

            return _wrap

        tl_mod = types.ModuleType("tilelang")
        tl_mod.PassConfigKey = _PassConfigKey
        tl_mod.jit = _jit
        tl_lang = types.ModuleType("tilelang.language")
        tl_lang.float32 = "float32"
        tl_lang.bfloat16 = "bfloat16"
        tl_lang.Tensor = lambda *a, **k: object
        tl_mod.language = tl_lang

        torch_mod = types.ModuleType("torch")
        torch_mod.float32 = "float32"
        torch_mod.bfloat16 = "bfloat16"
        torch_mod.tensor = lambda data, dtype="float32", device="cuda:0": _StubTensor((len(data),), dtype)

        covered_ops = set()
        with patch.dict(sys.modules, {"tilelang": tl_mod, "tilelang.language": tl_lang, "torch": torch_mod}):
            for spec in CASES.WAVE2_CASES:
                if spec["op"] in covered_ops:
                    continue
                covered_ops.add(spec["op"])
                inputs = {inp["name"]: _StubTensor(inp["shape"], inp["dtype"]) for inp in spec["inputs"]}
                outputs = {out["name"]: _StubTensor(out["shape"], out["dtype"]) for out in spec["outputs"]}
                RUNNER.execute_case(spec, inputs, outputs)
                if "out" in outputs:
                    self.assertTrue(outputs["out"].copied)
                else:
                    self.assertTrue(outputs["var"].copied)
        self.assertEqual(len(covered_ops), 18)
        self.assertEqual(len(seen_ops), 18)


class Wave2LeanWitnessTieTests(unittest.TestCase):
    """Tier-A F1: Tie Python/PyTorch re-implementations to every concrete Lean output-value witness."""

    def _run_ref(self, op: str, params: dict, x_rows: list[list[float]], out_specs: dict[str, tuple[tuple[int, ...], str]]):
        fake_torch = _make_fake_torch()
        inputs = {"x": NumericTensor(x_rows, dtype="float32")}
        outputs = {
            name: NumericTensor([0.0] * tensorfile.count(shape), shape=shape, dtype=dtype)
            for name, (shape, dtype) in out_specs.items()
        }
        spec = {"op": op, "params": params}
        with patch.dict(sys.modules, {"torch": fake_torch}):
            CASES.torch_reference(inputs, outputs, spec)
        return {name: t.tolist() for name, t in outputs.items()}

    def test_kl3_reduce_lean_concrete_witnesses(self):
        # bench/tilelang/examples/reduce/Check.lean#L9-L15,L28-L29,L31-L37,L41-L48 (four_runs):
        # Row 0 padding [47,47,47,47,47], Row 1 [-3,-1,-5,47,47] with M=2, N=5, B=3 -> sum=-9, max=-1
        rows_check = [[47.0, 47.0, 47.0, 47.0, 47.0], [-3.0, -1.0, -5.0, 47.0, 47.0]]
        for op in ("row_wise_sum", "row_wise_sum_reversed"):
            got = self._run_ref(op, {"m": 2, "n": 5, "b": 3}, rows_check, {"out": ((2,), "float32")})
            self.assertEqual(got["out"][1], -9.0)
        for op in ("row_wise_max", "row_wise_max_inlined"):
            got = self._run_ref(op, {"m": 2, "n": 5, "b": 3}, rows_check, {"out": ((2,), "float32")})
            self.assertEqual(got["out"][1], -1.0)

        # Wrong-axis lane-0 negative witness disagrees with positive sum (-3 != -9)
        neg = CASES.negative_expected_values("row_wise_sum_wrong_axis", rows_check, {"m": 2, "n": 5, "b": 3})
        self.assertEqual(neg["out"][1], -3.0)
        self.assertNotEqual(neg["out"][1], -9.0)

        # bench/equiv/examples/Check.lean#L291-L315,L346-L354 (client_pair4_rowWiseSum_variants):
        # Row 1 [5, 6, 7, 8] -> 26
        rows_eq_sum = [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]]
        for op in ("row_wise_sum", "row_wise_sum_reversed"):
            got = self._run_ref(op, {"m": 2, "n": 4, "b": 4}, rows_eq_sum, {"out": ((2,), "float32")})
            self.assertEqual(got["out"], [10.0, 26.0])

        # bench/equiv/examples/Check.lean#L360-L383,L421-L439 (client_pair5_rowWiseMax_variants):
        # Row 1 [5, 12, 7, 8] -> 12
        rows_eq_max = [[1.0, 2.0, 3.0, 4.0], [5.0, 12.0, 7.0, 8.0]]
        for op in ("row_wise_max", "row_wise_max_inlined"):
            got = self._run_ref(op, {"m": 2, "n": 4, "b": 4}, rows_eq_max, {"out": ((2,), "float32")})
            self.assertEqual(got["out"], [4.0, 12.0])

    def test_kl4_softmax_lean_concrete_witnesses(self):
        # bench/equiv/examples/Check.lean#L445-L470,L533-L577 (client_pair6 & client_pair7):
        # Row 1 = [0, ln(3)] -> [1/4, 3/4] = [0.25, 0.75] (exact in both BF16 and FP32)
        rows_eq = [[0.0, 0.0], [0.0, math.log(3.0)]]
        for op in ("naive_softmax", "stable_softmax"):
            got = self._run_ref(op, {"m": 2, "b": 2}, rows_eq, {"out": ((2, 2), "bfloat16")})
            self.assertEqual(got["out"][1], [0.25, 0.75])
        for op in ("batch_softmax", "online_softmax"):
            got = self._run_ref(op, {"m": 2, "b": 2}, rows_eq, {"out": ((2, 2), "float32")})
            self.assertAlmostEqual(got["out"][1][0], 0.25, places=6)
            self.assertAlmostEqual(got["out"][1][1], 0.75, places=6)

        # bench/tilelang/examples/softmax/Check.lean#L10-L37 (all_four):
        # Row 1 = [0, 1] -> [1/(1+e), e/(1+e)]
        rows_sm = [[0.0, 0.0], [0.0, 1.0]]
        e = math.e
        expected = [1.0 / (1.0 + e), e / (1.0 + e)]
        for op in ("naive_softmax", "stable_softmax"):
            got = self._run_ref(op, {"m": 2, "b": 2}, rows_sm, {"out": ((2, 2), "bfloat16")})
            self.assertEqual(got["out"][1], [_to_bf16(expected[0]), _to_bf16(expected[1])])
        for op in ("batch_softmax", "online_softmax"):
            got = self._run_ref(op, {"m": 2, "b": 2}, rows_sm, {"out": ((2, 2), "float32")})
            self.assertAlmostEqual(got["out"][1][0], expected[0], places=6)
            self.assertAlmostEqual(got["out"][1][1], expected[1], places=6)

    def test_kl5_logsumexp_lean_concrete_witnesses(self):
        # bench/tilelang/examples/logsumexp/Check.lean#L44-L60,L86-L121 (witness_logsumexp_reversed):
        # Row 0 [0,0,0] -> ln(3); Row 1 [2,2,2] -> 2 + ln(3)
        rows = [[0.0, 0.0, 0.0], [2.0, 2.0, 2.0]]
        exp_r0 = _to_bf16(math.log(3.0))
        exp_r1 = _to_bf16(2.0 + math.log(3.0))
        for op in ("direct_logsumexp", "stable_logsumexp", "guarded_logsumexp"):
            got = self._run_ref(op, {"m": 2, "n": 3}, rows, {"out": ((2,), "bfloat16")})
            self.assertEqual(got["out"], [exp_r0, exp_r1])

        # bench/tilelang/examples/logsumexp/Check.lean#L147-L182 (witness_guarded_keep_branch):
        # [0] -> 0
        got_keep = self._run_ref("guarded_logsumexp", {"m": 1, "n": 1}, [[0.0]], {"out": ((1,), "bfloat16")})
        self.assertEqual(got_keep["out"], [0.0])

        # bench/tilelang/examples/logsumexp/Check.lean#L198-L204 (witness_shift_invariance):
        # [5, 5, 5] -> 5 + ln(3)
        got_shift = self._run_ref("stable_logsumexp", {"m": 1, "n": 3}, [[5.0, 5.0, 5.0]], {"out": ((1,), "bfloat16")})
        self.assertEqual(got_shift["out"], [_to_bf16(5.0 + math.log(3.0))])

        # bench/tilelang/examples/logsumexp/Check.lean#L234-L238 (witness_missing_max_negative):
        # [2, 2, 2] -> ln(3) != 2 + ln(3)
        neg_mm = CASES.negative_expected_values("logsumexp_missing_max", rows, {"m": 2, "n": 3})
        self.assertAlmostEqual(neg_mm["out"][1], math.log(3.0), places=12)
        self.assertNotAlmostEqual(neg_mm["out"][1], 2.0 + math.log(3.0), places=2)

        # bench/tilelang/examples/logsumexp/Check.lean#L252-L256 (witness_wrong_reduce_negative):
        # [2, 2, 2] -> 2 != 2 + ln(3)
        neg_wr = CASES.negative_expected_values("logsumexp_wrong_reduce", rows, {"m": 2, "n": 3})
        self.assertAlmostEqual(neg_wr["out"][1], 2.0, places=12)
        self.assertNotAlmostEqual(neg_wr["out"][1], 2.0 + math.log(3.0), places=2)

    def test_kl5_welford_lean_concrete_witnesses(self):
        # bench/tilelang/examples/welford/Check.lean#L42-L63,L86-L137 (witness_welford_reversed):
        # Row 0 [1,3,5,7] -> Mean=4, M2=20, Var=5; Row 1 [2,2,6,10] -> Mean=5, M2=44, Var=11
        rows = [[1.0, 3.0, 5.0, 7.0], [2.0, 2.0, 6.0, 10.0]]
        out_specs = {"mean": ((2,), "bfloat16"), "m2": ((2,), "float32"), "var": ((2,), "bfloat16")}
        for op in ("welford_online", "welford_twopass"):
            got = self._run_ref(op, {"m": 2, "n": 4}, rows, out_specs)
            self.assertEqual(got["mean"], [4.0, 5.0])
            self.assertEqual(got["m2"], [20.0, 44.0])
            self.assertEqual(got["var"], [5.0, 11.0])

        # bench/tilelang/examples/welford/Check.lean#L181-L188 (witness_welford_single_row_triton_spec):
        got_tr = self._run_ref(
            "welford_online",
            {"m": 1, "n": 4},
            [[1.0, 3.0, 5.0, 7.0]],
            {"mean": ((1,), "bfloat16"), "var": ((1,), "bfloat16")},
        )
        self.assertEqual(got_tr["mean"], [4.0])
        self.assertEqual(got_tr["var"], [5.0])

        # bench/tilelang/examples/welford/Check.lean#L232-L238 (witness_sq_delta_negative):
        # [1, 3, 5, 7] -> M2 = 30 != 20, Var = 7.5 != 5
        neg_sq = CASES.negative_expected_values("welford_online_sq_delta", rows, {"m": 2, "n": 4})
        self.assertEqual(neg_sq["mean"][0], 4.0)
        self.assertEqual(neg_sq["m2"][0], 30.0)
        self.assertEqual(neg_sq["var"][0], 7.5)

        # bench/tilelang/examples/welford/Check.lean#L259-L265 (witness_reset_in_loop_negative):
        # [1, 3, 5, 7] -> M2 = 12 != 20, Var = 3 != 5
        neg_rst = CASES.negative_expected_values("welford_online_reset_in_loop", rows, {"m": 2, "n": 4})
        self.assertEqual(neg_rst["mean"][0], 4.0)
        self.assertEqual(neg_rst["m2"][0], 12.0)
        self.assertEqual(neg_rst["var"][0], 3.0)


class Wave2JudgeAndForbiddenOutcomeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.batch = RUNNER.build_batch()
        cls.ref_cache = {
            test["id"]: _eval_torch_ref_for_test(test, CASES.CASE_BY_ID[test["id"]])
            for test in cls.batch["tests"]
        }

    def _build_bundle(self, raw: Path, *, wrong_axis_mode: str = "compile_rejected") -> None:
        manifest_tests = {}
        write_json(raw / "env.json", _fake_env())
        for test in self.batch["tests"]:
            tid = test["id"]
            spec = CASES.CASE_BY_ID[tid]
            tdir = raw / tid
            tdir.mkdir(parents=True, exist_ok=True)
            inputs_meta = {
                inp["name"]: {
                    "match": True,
                    "sha256": inp["sha256"],
                    "expected_sha256": inp["sha256"],
                }
                for inp in test["inputs"]
            }
            if spec["control_kind"] == "negative_refusal_or_disagree" and wrong_axis_mode == "compile_rejected":
                meta = {
                    "status": "compile_error",
                    "exit_code": gpurun_run.COMPILE_ERROR_EXIT,
                    "repeats": 1,
                    "inputs": inputs_meta,
                    "outputs": {},
                    "compile_options": test["launch"]["compile_options"],
                    "platform": _fake_platform(),
                }
                (tdir / "stderr.log").write_text(
                    f"{RUNNER.COMPILE_ERROR_TAG} for {tid}\n", encoding="utf-8"
                )
                write_json(tdir / "meta.json", meta)
                manifest_tests[tid] = "compile_error"
                continue

            ref_tensors = self.ref_cache[tid]
            if spec["control_kind"] in CASES.NEGATIVE_CONTROL_KINDS:
                out_tensors = CASES.negative_expected_tensors(test, spec)
            else:
                out_tensors = ref_tensors

            outputs_meta = {}
            (tdir / "out").mkdir(parents=True, exist_ok=True)
            (tdir / "ref").mkdir(parents=True, exist_ok=True)
            for out_spec in test["outputs"]:
                name = out_spec["name"]
                out_digest = tensorfile.write(tdir / "out" / f"{name}.tensor", out_tensors[name])
                ref_digest = tensorfile.write(tdir / "ref" / f"{name}.tensor", ref_tensors[name])
                outputs_meta[f"out/{name}.tensor"] = out_digest
                outputs_meta[f"ref/{name}.tensor"] = ref_digest

            meta = {
                "status": "ok",
                "repeats": 1,
                "inputs": inputs_meta,
                "outputs": outputs_meta,
                "compile_options": test["launch"]["compile_options"],
                "platform": _fake_platform(),
            }
            write_json(tdir / "meta.json", meta)
            manifest_tests[tid] = "ok"

        manifest = {
            "batch_id": self.batch["batch_id"],
            "protocol": self.batch["protocol"],
            "mode": self.batch["mode"],
            "request_commit": SHA,
            "started": "2026-12-20T00:00:00Z",
            "finished": "2026-12-20T00:01:00Z",
            "env_mismatch": [],
            "limits_exceeded": False,
            "tests": manifest_tests,
        }
        write_json(raw / "manifest.json", manifest)
        (raw / "DONE").write_text("", encoding="utf-8")

    def test_baseline_bundle_passes_and_renders_markdown(self):
        with TemporaryDirectory() as tmp:
            raw = Path(tmp)
            self._build_bundle(raw)
            report = JUDGE.judge(raw, SHA)
            self.assertTrue(report["all_passed"])
            self.assertEqual(report["total_cases"], 35)
            self.assertEqual(report["agree_count"], 34)
            self.assertEqual(report["boundary_count"], 1)
            self.assertEqual(report["disagree_count"], 0)
            self.assertEqual(report["counts"]["match_bit_identical"], 29)
            self.assertEqual(report["counts"]["out_of_model_scope"], 1)
            self.assertEqual(report["counts"]["expected_negative_disagreement"], 4)
            self.assertEqual(report["counts"]["expected_compile_rejected"], 1)

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = JUDGE.main([str(raw), "--request-commit", SHA, "--format", "markdown"])
            self.assertEqual(rc, 0)
            self.assertIn("`tilelang-examples-w2-002`", buf.getvalue())
            self.assertIn("`out_of_model_scope`", buf.getvalue())
            self.assertIn("`expected_negative_disagreement`", buf.getvalue())
            self.assertIn("`expected_compile_rejected`", buf.getvalue())

    def test_wrong_axis_ok_lane0_disagreement_passes(self):
        with TemporaryDirectory() as tmp:
            raw = Path(tmp)
            self._build_bundle(raw, wrong_axis_mode="ok_disagree")
            report = JUDGE.judge(raw, SHA)
            self.assertTrue(report["all_passed"])
            row = next(r for r in report["rows"] if r["id"] == "reduce/row_wise_sum_wrong_axis/normal")
            self.assertEqual(row["classification"], "expected_negative_disagreement")

    def test_forbidden_outcome_every_entry_and_forced_positive_negatives_rejected(self):
        """Tier-A F2: Corrupting ANY of the 35 entries (or forcing any negative to match positive) fails the judge."""
        with TemporaryDirectory() as tmp:
            raw = Path(tmp)
            self._build_bundle(raw)
            baseline = JUDGE.judge(raw, SHA)
            self.assertTrue(baseline["all_passed"])
            self.assertEqual(len(self.batch["tests"]), 35)

            checked_entries = 0
            checked_forced_positives = 0
            # Baseline already verified unmocked build_batch(); reuse it inside the 35-entry loop.
            with patch.object(JUDGE.RUNNER, "build_batch", return_value=self.batch):
                for test in self.batch["tests"]:
                    tid = test["id"]
                    spec = CASES.CASE_BY_ID[tid]
                    tdir = raw / tid
                    meta_path = tdir / "meta.json"
                    manifest_path = raw / "manifest.json"
                    orig_meta_text = meta_path.read_text(encoding="utf-8")
                    orig_manifest_text = manifest_path.read_text(encoding="utf-8")

                    if spec["control_kind"] == "negative_refusal_or_disagree":
                        stderr_path = tdir / "stderr.log"
                        orig_stderr = stderr_path.read_text(encoding="utf-8")
                        try:
                            # 1) Untagged compile error fails
                            stderr_path.write_text("untagged compiler crash\n", encoding="utf-8")
                            with self.subTest(case=tid, mode="untagged_compile_error"):
                                rep = JUDGE.judge(raw, SHA)
                                self.assertFalse(rep["all_passed"])
                                row = next(r for r in rep["rows"] if r["id"] == tid)
                                self.assertEqual(row["classification"], "compile_error")

                            # 2) Forced-positive (status=ok, out == positive ref) fails!
                            (tdir / "out").mkdir(parents=True, exist_ok=True)
                            (tdir / "ref").mkdir(parents=True, exist_ok=True)
                            ref_t = self.ref_cache[tid]["out"]
                            ref_d = tensorfile.write(tdir / "ref/out.tensor", ref_t)
                            pos_d = tensorfile.write(tdir / "out/out.tensor", ref_t)
                            meta = json.loads(orig_meta_text)
                            meta["status"] = "ok"
                            meta.pop("exit_code", None)
                            meta["outputs"] = {"out/out.tensor": pos_d, "ref/out.tensor": ref_d}
                            write_json(meta_path, meta)
                            manifest = json.loads(orig_manifest_text)
                            manifest["tests"][tid] = "ok"
                            write_json(manifest_path, manifest)

                            with self.subTest(case=tid, mode="forced_positive"):
                                rep = JUDGE.judge(raw, SHA)
                                self.assertFalse(rep["all_passed"])
                                row = next(r for r in rep["rows"] if r["id"] == tid)
                                self.assertEqual(row["classification"], "unexpected_positive_match")
                                checked_forced_positives += 1

                            # 3) Corrupted arbitrary output fails!
                            out_spec, = test["outputs"]
                            bad_t = tensorfile.Tensor(
                                out_spec["dtype"],
                                tuple(out_spec["shape"]),
                                _pack_constant(out_spec["dtype"], out_spec["shape"], 999.0),
                            )
                            bad_d = tensorfile.write(tdir / "out/out.tensor", bad_t)
                            meta["outputs"]["out/out.tensor"] = bad_d
                            write_json(meta_path, meta)

                            with self.subTest(case=tid, mode="corrupted_output"):
                                rep = JUDGE.judge(raw, SHA)
                                self.assertFalse(rep["all_passed"])
                                row = next(r for r in rep["rows"] if r["id"] == tid)
                                self.assertEqual(row["classification"], "negative_output_mismatch")
                        finally:
                            stderr_path.write_text(orig_stderr, encoding="utf-8")
                            meta_path.write_text(orig_meta_text, encoding="utf-8")
                            manifest_path.write_text(orig_manifest_text, encoding="utf-8")
                            for p in (tdir / "out/out.tensor", tdir / "ref/out.tensor"):
                                if p.exists():
                                    p.unlink()
                        checked_entries += 1
                        continue

                    # Positive, variant, and deterministic negative_disagree entries:
                    # 1) Corrupt EVERY output tensor one at a time
                    for out_spec in test["outputs"]:
                        name = out_spec["name"]
                        out_path = tdir / "out" / f"{name}.tensor"
                        orig_bytes = out_path.read_bytes()
                        try:
                            bad_tensor = tensorfile.Tensor(
                                out_spec["dtype"],
                                tuple(out_spec["shape"]),
                                _pack_constant(out_spec["dtype"], out_spec["shape"], 999.0),
                            )
                            bad_digest = tensorfile.write(out_path, bad_tensor)
                            meta = json.loads(orig_meta_text)
                            meta["outputs"][f"out/{name}.tensor"] = bad_digest
                            write_json(meta_path, meta)

                            with self.subTest(case=tid, output=name, mode="corrupted_output"):
                                rep = JUDGE.judge(raw, SHA)
                                self.assertFalse(rep["all_passed"])
                                row = next(r for r in rep["rows"] if r["id"] == tid)
                                expected_cls = (
                                    "negative_output_mismatch"
                                    if spec["control_kind"] == "negative_disagree"
                                    else "numerical_mismatch"
                                )
                                self.assertEqual(row["classification"], expected_cls)
                                self.assertNotIn(row["classification"], JUDGE.PASSING_CLASSIFICATIONS)
                        finally:
                            out_path.write_bytes(orig_bytes)
                            meta_path.write_text(orig_meta_text, encoding="utf-8")

                    # 2) Forced-positive check for EVERY deterministic negative control!
                    if spec["control_kind"] == "negative_disagree":
                        for name in spec["must_disagree_outputs"]:
                            out_path = tdir / "out" / f"{name}.tensor"
                            ref_path = tdir / "ref" / f"{name}.tensor"
                            orig_bytes = out_path.read_bytes()
                            try:
                                ref_bytes = ref_path.read_bytes()
                                out_path.write_bytes(ref_bytes)
                                ref_digest = tensorfile.read(ref_path).sha256()
                                meta = json.loads(orig_meta_text)
                                meta["outputs"][f"out/{name}.tensor"] = ref_digest
                                write_json(meta_path, meta)

                                with self.subTest(case=tid, output=name, mode="forced_positive"):
                                    rep = JUDGE.judge(raw, SHA)
                                    self.assertFalse(rep["all_passed"])
                                    row = next(r for r in rep["rows"] if r["id"] == tid)
                                    self.assertEqual(row["classification"], "unexpected_positive_match")
                                    self.assertNotIn(row["classification"], JUDGE.PASSING_CLASSIFICATIONS)
                            finally:
                                out_path.write_bytes(orig_bytes)
                                meta_path.write_text(orig_meta_text, encoding="utf-8")
                        checked_forced_positives += 1

                    checked_entries += 1

            self.assertEqual(checked_entries, 35)
            self.assertEqual(checked_forced_positives, 5)

    def test_footprint_sentinel_leak_and_invalid_evidence_rejected(self):
        with TemporaryDirectory() as tmp:
            raw = Path(tmp)
            self._build_bundle(raw)
            # Footprint sentinel leak on first case
            tid = self.batch["tests"][0]["id"]
            out_spec = self.batch["tests"][0]["outputs"][0]
            sentinel_t = tensorfile.filled(out_spec["dtype"], out_spec["shape"], out_spec["sentinel"])
            d = tensorfile.write(raw / tid / "out/out.tensor", sentinel_t)
            meta = json.loads((raw / tid / "meta.json").read_text(encoding="utf-8"))
            meta["outputs"]["out/out.tensor"] = d
            write_json(raw / tid / "meta.json", meta)
            rep = JUDGE.judge(raw, SHA)
            self.assertFalse(rep["all_passed"])
            self.assertEqual(rep["rows"][0]["classification"], "footprint_mismatch")

            # Wrong request commit rejected with ValueError / exit 2
            with self.assertRaises(ValueError):
                JUDGE.judge(raw, "c" * 40)
            (raw / "DONE").unlink()
            with self.assertRaises(ValueError):
                JUDGE.judge(raw, SHA)

    def test_stated_boundaries_nan_out_of_model_scope_and_welford_compile_refusal(self):
        """Issue #2372: NaN drop on row_wise_max/special and ones_f refusal on welford_twopass are reported apart from agree/disagree; any other failure still fails."""
        with TemporaryDirectory() as tmp:
            raw = Path(tmp)
            self._build_bundle(raw)

            # 1) Reproduce #2368 candidate A: drop NaN on row 3 of reduce/row_wise_max/special
            spec_id = "reduce/row_wise_max/special"
            ref_t = self.ref_cache[spec_id]["out"]
            ref_vals = list(tensorfile.read(raw / spec_id / "ref/out.tensor").data)
            self.assertEqual(len(ref_vals), 32)
            out_floats = list(struct.unpack("<8f", ref_t.data))
            self.assertTrue(math.isnan(out_floats[3]))
            out_floats[3] = 1.395751953125
            nan_drop_t = tensorfile.Tensor("fp32", (8,), struct.pack("<8f", *out_floats))
            d_drop = tensorfile.write(raw / spec_id / "out/out.tensor", nan_drop_t)
            meta_spec = json.loads((raw / spec_id / "meta.json").read_text(encoding="utf-8"))
            meta_spec["outputs"]["out/out.tensor"] = d_drop
            write_json(raw / spec_id / "meta.json", meta_spec)

            # 2) Reproduce #2368 candidate B: TileLang LayoutInference refusal on all 3 welford_twopass entries
            manifest = json.loads((raw / "manifest.json").read_text(encoding="utf-8"))
            for wid in sorted(CASES.STATED_COMPILE_REFUSAL_CASE_IDS):
                wdir = raw / wid
                wmeta = json.loads((wdir / "meta.json").read_text(encoding="utf-8"))
                wmeta["status"] = "compile_error"
                wmeta["exit_code"] = gpurun_run.COMPILE_ERROR_EXIT
                wmeta["outputs"] = {}
                write_json(wdir / "meta.json", wmeta)
                (wdir / "stderr.log").write_text(
                    "tvm.error.InternalError: Check failed: layout_map.count(buffer) != 0 (0 vs. 0) : "
                    f"{CASES.WELFORD_TWOPASS_COMPILE_REFUSAL_SIGNATURE}.\n"
                    "  --> <repo>/bench/tilelang/examples/welford/kernels.py:93:1\n"
                    "     |\n"
                    " 93 |         ones_f = T.alloc_fragment([N], T.float32)\n"
                    "     |         ^\n\n"
                    "The above exception was the direct cause of the following exception:\n"
                    f"gpurun_entry_runner.{RUNNER.COMPILE_ERROR_TAG} for {wid}\n",
                    encoding="utf-8",
                )
                manifest["tests"][wid] = "compile_error"
            write_json(raw / "manifest.json", manifest)

            rep = JUDGE.judge(raw, SHA)
            self.assertTrue(rep["all_passed"])
            self.assertEqual(rep["agree_count"], 31)
            self.assertEqual(rep["boundary_count"], 4)
            self.assertEqual(rep["disagree_count"], 0)
            self.assertEqual(rep["counts"]["out_of_model_scope"], 1)
            self.assertEqual(rep["counts"]["compile_refusal"], 3)
            for wid in sorted(CASES.STATED_COMPILE_REFUSAL_CASE_IDS):
                wrow = next(r for r in rep["rows"] if r["id"] == wid)
                self.assertTrue(
                    wrow["error_summary"].startswith("tvm.error.InternalError:"),
                    wrow["error_summary"],
                )
                self.assertIn(CASES.WELFORD_TWOPASS_COMPILE_REFUSAL_SIGNATURE, wrow["error_summary"])
                self.assertNotIn("^", wrow["error_summary"])

            # CLI exit code is 0 on stated-boundary bundle
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = JUDGE.main([str(raw), "--request-commit", SHA, "--format", "markdown"])
            self.assertEqual(rc, 0)
            self.assertIn("`compile_refusal`", buf.getvalue())

            # 3) Real disagreement on another entry STILL FAILS (exit 1)
            other_id = "reduce/row_wise_max/normal"
            other_path = raw / other_id / "out/out.tensor"
            other_meta_path = raw / other_id / "meta.json"
            orig_other = other_path.read_bytes()
            orig_other_meta = other_meta_path.read_text(encoding="utf-8")
            try:
                bad_t = tensorfile.Tensor("fp32", (4,), struct.pack("<4f", 99.0, 99.0, 99.0, 99.0))
                d_bad = tensorfile.write(other_path, bad_t)
                m = json.loads(orig_other_meta)
                m["outputs"]["out/out.tensor"] = d_bad
                write_json(other_meta_path, m)
                buf2 = io.StringIO()
                with contextlib.redirect_stdout(buf2):
                    rc_bad = JUDGE.main([str(raw), "--request-commit", SHA])
                self.assertEqual(rc_bad, 1)
                rep_bad = json.loads(buf2.getvalue())
                self.assertFalse(rep_bad["all_passed"])
                self.assertEqual(rep_bad["disagree_count"], 1)
                row = next(r for r in rep_bad["rows"] if r["id"] == other_id)
                self.assertEqual(row["classification"], "numerical_mismatch")
            finally:
                other_path.write_bytes(orig_other)
                other_meta_path.write_text(orig_other_meta, encoding="utf-8")

            # 4) Corrupting a FINITE row (row 2) of reduce/row_wise_max/special STILL FAILS
            orig_spec_out = (raw / spec_id / "out/out.tensor").read_bytes()
            orig_spec_meta = (raw / spec_id / "meta.json").read_text(encoding="utf-8")
            try:
                bad_finite = list(out_floats)
                bad_finite[2] = 42.0
                d_bf = tensorfile.write(
                    raw / spec_id / "out/out.tensor",
                    tensorfile.Tensor("fp32", (8,), struct.pack("<8f", *bad_finite)),
                )
                m = json.loads(orig_spec_meta)
                m["outputs"]["out/out.tensor"] = d_bf
                write_json(raw / spec_id / "meta.json", m)
                rep_bf = JUDGE.judge(raw, SHA)
                self.assertFalse(rep_bf["all_passed"])
                row = next(r for r in rep_bf["rows"] if r["id"] == spec_id)
                self.assertEqual(row["classification"], "numerical_mismatch")
            finally:
                (raw / spec_id / "out/out.tensor").write_bytes(orig_spec_out)
                (raw / spec_id / "meta.json").write_text(orig_spec_meta, encoding="utf-8")

            # 5) Wrong-cause compile error on welford_twopass STILL FAILS
            wid0 = "welford/welford_twopass/single_row"
            w_stderr = raw / wid0 / "stderr.log"
            orig_w_stderr = w_stderr.read_text(encoding="utf-8")
            try:
                w_stderr.write_text(f"{RUNNER.COMPILE_ERROR_TAG} for {wid0}: unrelated nvcc error\n", encoding="utf-8")
                rep_wc = JUDGE.judge(raw, SHA)
                self.assertFalse(rep_wc["all_passed"])
                row = next(r for r in rep_wc["rows"] if r["id"] == wid0)
                self.assertEqual(row["classification"], "compile_rejected")
            finally:
                w_stderr.write_text(orig_w_stderr, encoding="utf-8")

            # 6) Compile error on welford_online (even with ones_f text!) STILL FAILS
            online_id = "welford/welford_online/single_row"
            o_meta_path = raw / online_id / "meta.json"
            orig_o_meta = o_meta_path.read_text(encoding="utf-8")
            orig_manifest_text = (raw / "manifest.json").read_text(encoding="utf-8")
            try:
                om = json.loads(orig_o_meta)
                om["status"] = "compile_error"
                om["exit_code"] = gpurun_run.COMPILE_ERROR_EXIT
                om["outputs"] = {}
                write_json(o_meta_path, om)
                (raw / online_id / "stderr.log").write_text(
                    f"{CASES.WELFORD_TWOPASS_COMPILE_REFUSAL_SIGNATURE}\n{RUNNER.COMPILE_ERROR_TAG} for {online_id}\n",
                    encoding="utf-8",
                )
                mm = json.loads(orig_manifest_text)
                mm["tests"][online_id] = "compile_error"
                write_json(raw / "manifest.json", mm)
                rep_on = JUDGE.judge(raw, SHA)
                self.assertFalse(rep_on["all_passed"])
                row = next(r for r in rep_on["rows"] if r["id"] == online_id)
                self.assertEqual(row["classification"], "compile_rejected")
            finally:
                o_meta_path.write_text(orig_o_meta, encoding="utf-8")
                (raw / "manifest.json").write_text(orig_manifest_text, encoding="utf-8")


if __name__ == "__main__":
    unittest.main()
