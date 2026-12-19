"""CPU-only unit tests for `tilelang-gemm-sm90-001` manifest, factories, and isolation.

Uses stdlib Python 3 + repo `scripts/` modules only (no Torch, TileLang, or CUDA).
"""
from contextlib import nullcontext, redirect_stderr
import io
from itertools import product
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
sys.path[:0] = [str(HERE), str(ROOT / "scripts")]

from gpurun import run
from gpurun.bundle import write_json
from interp import gen_inputs, tensorfile
from interp.compare import decode
import runner


def _round_to_dtype(value, dtype):
    if dtype == "fp32":
        return struct.unpack("<f", struct.pack("<f", float(value)))[0]
    if dtype == "fp16":
        return struct.unpack("<e", struct.pack("<e", float(value)))[0]
    if dtype == "bf16":
        raw = gen_inputs.encode_float("bf16", float(value))
        bits = int.from_bytes(raw, "little")
        return struct.unpack("<f", struct.pack("<I", bits << 16))[0]
    raise ValueError(f"unsupported dtype {dtype!r}")


class CpuMatrix:
    """Minimal finite 2D matrix stand-in for PyTorch CUDA tensors on CPU."""

    def __init__(self, shape, dtype="fp32", fill=None):
        self.shape = tuple(shape)
        self.dtype = dtype
        m, n = self.shape
        self.rows = [
            [_round_to_dtype(fill(i, j), dtype) if fill is not None else None for j in range(n)]
            for i in range(m)
        ]

    def __getitem__(self, ij):
        i, j = ij
        return self.rows[i][j]

    def __setitem__(self, ij, value):
        i, j = ij
        self.rows[i][j] = _round_to_dtype(value, self.dtype)

    def copy_(self, other):
        if self.shape != other.shape:
            raise ValueError(f"copy shape mismatch: {self.shape} vs {other.shape}")
        self.rows = [[_round_to_dtype(v, self.dtype) for v in row] for row in other.rows]

    def float(self):
        return CpuMatrix(self.shape, "fp32", lambda i, j: self.rows[i][j])

    @property
    def T(self):
        return CpuMatrix(self.shape[::-1], self.dtype, lambda i, j: self.rows[j][i])

    def __matmul__(self, other):
        if self.shape[1] != other.shape[0]:
            raise ValueError(f"matmul shape mismatch: {self.shape} @ {other.shape}")
        cols = list(zip(*other.rows))
        return CpuMatrix(
            (self.shape[0], other.shape[1]),
            "fp32",
            lambda i, j: sum(a * b for a, b in zip(self.rows[i], cols[j])),
        )


def _tensor_to_matrix(tensor):
    values = decode(tensor)[0]
    m, n = tensor.shape
    return CpuMatrix(tensor.shape, tensor.dtype, lambda i, j: values[i * n + j])


def _matrix_to_tensor(matrix, like):
    flat = [v for row in matrix.rows for v in row]
    if like.dtype == "fp32":
        data = struct.pack(f"<{len(flat)}f", *flat)
    elif like.dtype == "fp16":
        data = struct.pack(f"<{len(flat)}e", *flat)
    elif like.dtype == "bf16":
        data = b"".join(gen_inputs.encode_float("bf16", v) for v in flat)
    else:
        raise ValueError(f"unsupported dtype {like.dtype!r}")
    return tensorfile.Tensor(like.dtype, like.shape, data)


DTYPE_REVERSE = {v: k for k, v in runner.TILELANG_DTYPES.items()}


class FakeTileLangLanguage(ModuleType):
    """CPU stand-in for `tilelang.language` capturing allocations, layouts, and ops."""

    def __init__(self):
        super().__init__("tilelang.language")
        self.__file__ = __file__
        self.allocations = []
        self.layouts = {}
        self.fragment_copies = []
        self.gemm_calls = []

    def Tensor(self, shape, dtype):
        return CpuMatrix

    def prim_func(self, fn):
        return fn

    def Kernel(self, grid, threads):
        if (grid, threads) != (1, runner.THREADS):
            raise ValueError(f"unexpected launch grid={grid}, threads={threads}")
        return nullcontext()

    def alloc_shared(self, shape, dtype, scope="shared.dyn"):
        buf = CpuMatrix(shape, DTYPE_REVERSE[dtype])
        self.allocations.append((scope, dtype, buf))
        return buf

    def alloc_fragment(self, shape, dtype):
        buf = CpuMatrix(shape, DTYPE_REVERSE[dtype])
        self.allocations.append(("local.fragment", dtype, buf))
        return buf

    def clear(self, buf):
        buf.copy_(CpuMatrix(buf.shape, buf.dtype, lambda i, j: 0.0))

    def Fragment(self, shape, forward_fn):
        return tuple(forward_fn(i, j) for i, j in product(range(shape[0]), range(shape[1])))

    def annotate_layout(self, mapping):
        self.layouts.update(mapping)

    def copy(self, src, dst):
        if src in self.layouts and dst in self.layouts:
            self.fragment_copies.append((src, dst))
        dst.copy_(src)

    def gemm(self, a, b, c, transpose_A=False, transpose_B=False):
        self.gemm_calls.append((transpose_A, transpose_B))
        lhs = a.T if transpose_A else a
        rhs = b.T if transpose_B else b
        result = lhs.float() @ rhs.float()
        for i, j in product(range(c.shape[0]), range(c.shape[1])):
            c[i, j] = c[i, j] + result[i, j]


def _fake_modules(compile_fn=None):
    lang = FakeTileLangLanguage()
    pkg = ModuleType("tilelang")
    pkg.language = lang
    pkg.compile = compile_fn if compile_fn is not None else (lambda fn: fn)
    fake_torch = SimpleNamespace(cuda=SimpleNamespace(synchronize=lambda: None))
    return {"tilelang": pkg, "tilelang.language": lang, "torch": fake_torch}, lang


class BatchManifestAndRunnerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.batch = run.load_batch(HERE)
        cls.cases = {t["id"]: t for t in cls.batch["tests"]}

    def test_manifest_matches_generator_and_cli_check(self):
        self.assertEqual(self.batch, runner.build_batch())
        self.assertEqual(self.batch["protocol"], 1)
        self.assertEqual(self.batch["batch_id"], "tilelang-gemm-sm90-001")
        self.assertEqual(self.batch["mode"], "compare")
        self.assertIsNone(self.batch["supersedes"])
        self.assertEqual(self.batch["requires"], {"sm": 90, "gpus": 1, "env": "tilelang"})
        self.assertEqual(len(self.cases), 24)
        proc = subprocess.run(
            [sys.executable, "-B", str(HERE / "runner.py"), "--check"],
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_required_five_combinations_and_controls_covered(self):
        ids = set(self.cases)
        # 0. Baseline control
        self.assertIn("ss-nn-fp16-fp32", ids)
        # 1. sr
        self.assertTrue({"sr-nn-fp16-fp32", "sr-nn-fp16-fp16", "sr-nn-bf16-fp32"}.issubset(ids))
        # 2. rr
        self.assertTrue({"rr-nn-fp16-fp32", "rr-nn-fp16-fp16", "rr-nn-bf16-fp32"}.issubset(ids))
        # 3. rs +/- trans_A
        self.assertTrue({
            "rs-nn-fp16-fp32", "rs-tn-fp16-fp32",
            "rs-nn-fp16-fp16", "rs-tn-fp16-fp16",
            "rs-nn-bf16-fp32", "rs-tn-bf16-fp32",
        }.issubset(ids))
        # 4. ss fp16->fp16, bf16->fp32, and transposes
        self.assertTrue({
            "ss-nn-fp16-fp16", "ss-nn-bf16-fp32",
            "ss-nt-fp16-fp32", "ss-tn-fp16-fp32",
            "ss-tt-fp16-fp16", "ss-nt-bf16-fp32",
        }.issubset(ids))
        # 5. fragment-to-fragment copy (same, cast, remap_reg, remap_thread)
        self.assertTrue({
            "frag-copy-same-fp32-fp32",
            "frag-copy-same-fp16-fp16",
            "frag-copy-cast-fp32-fp16",
            "frag-copy-remap-reg-fp16",
            "frag-copy-remap-thread-fp16",
        }.issubset(ids))

    def test_all_24_cases_execute_via_gpurun_child_on_cpu(self):
        scope_map = {"s": "shared.dyn", "r": "local.fragment"}
        for spec in runner.CASE_SPECS:
            case_id = spec["id"]
            test = self.cases[case_id]
            with self.subTest(case=case_id), TemporaryDirectory() as tmp:
                work = Path(tmp)
                checks = run.write_inputs(test, work)
                self.assertTrue(all(c["match"] for c in checks.values()))
                write_json(work / "spec.json", {"test": test, "mode": "compare", "root": str(ROOT)})
                fake_mods, lang = _fake_modules()
                with patch.dict(sys.modules, fake_mods), \
                        patch.object(run, "to_torch", _tensor_to_matrix), \
                        patch.object(run, "from_torch", _matrix_to_tensor):
                    run.child(work)

                out = tensorfile.read(work / "out/out.tensor")
                ref = tensorfile.read(work / "ref/out.tensor")
                sentinel = test["outputs"][0]["sentinel"]
                self.assertEqual(out, ref)
                self.assertTrue(all(tensorfile.written_mask(out, sentinel)))

                if spec["kind"] == "gemm":
                    expected_scopes = [scope_map[p] for p in spec["placement"]] + ["local.fragment"]
                    self.assertEqual([s for s, _, _ in lang.allocations], expected_scopes)
                    self.assertEqual(lang.gemm_calls, [(spec["transpose_a"], spec["transpose_b"])])
                else:
                    self.assertEqual([s for s, _, _ in lang.allocations], ["local.fragment", "local.fragment"])
                    if spec["layout_mode"] == "remap_reg":
                        self._check_remap_reg_layout(lang)
                    elif spec["layout_mode"] == "remap_thread":
                        self._check_remap_thread_layout(lang)
                    else:
                        self.assertEqual(lang.layouts, {})

    def _check_remap_reg_layout(self, lang):
        self.assertEqual(len(lang.fragment_copies), 1)
        src, dst = lang.fragment_copies[0]
        src_map, dst_map = lang.layouts[src], lang.layouts[dst]
        self.assertNotEqual(src_map, dst_map)
        self.assertEqual(set(src_map), set(product(range(128), range(16))))
        self.assertEqual(set(dst_map), set(src_map))
        # Every element keeps the same owner thread; only local register index changes.
        self.assertEqual([t for t, _ in src_map], [t for t, _ in dst_map])

    def _check_remap_thread_layout(self, lang):
        self.assertEqual(len(lang.fragment_copies), 1)
        src, dst = lang.fragment_copies[0]
        src_map, dst_map = lang.layouts[src], lang.layouts[dst]
        self.assertNotEqual(src_map, dst_map)
        self.assertEqual(set(src_map), set(product(range(128), range(16))))
        self.assertEqual(set(dst_map), set(src_map))
        # Every element changes owner thread by +1 mod 128 while keeping local register index.
        for (ts, rs), (td, rd) in zip(src_map, dst_map):
            self.assertEqual(td, (ts + 1) % 128)
            self.assertEqual(rd, rs)

    def test_compile_error_vs_runtime_error_exit_codes(self):
        def compile_fail(_prim_func):
            raise RuntimeError("TVMError: unsupported WGMMA operand scope")

        def launch_fail(*_args):
            raise RuntimeError("CUDA illegal memory access")

        for case_id in ("sr-nn-fp16-fp32", "frag-copy-remap-thread-fp16"):
            test = self.cases[case_id]
            entry_fn = run.load_entry(test["entry"], ROOT)
            inputs = {
                inp["name"]: CpuMatrix(inp["shape"], inp["dtype"], lambda i, j: 1.0)
                for inp in test["inputs"]
            }
            outputs = {
                out["name"]: CpuMatrix(out["shape"], out["dtype"], lambda i, j: 0.0)
                for out in test["outputs"]
            }
            with self.subTest(case=case_id):
                fake_mods, _ = _fake_modules(compile_fn=compile_fail)
                buf = io.StringIO()
                with patch.dict(sys.modules, fake_mods), redirect_stderr(buf):
                    code = run.child_main(None, lambda _: entry_fn(inputs, outputs, test["launch"]))
                self.assertEqual(code, run.COMPILE_ERROR_EXIT)
                self.assertIn(runner.COMPILE_ERROR_TAG, buf.getvalue())
                self.assertIn("unsupported WGMMA operand scope", buf.getvalue())

                fake_mods, _ = _fake_modules(compile_fn=lambda _fn: launch_fail)
                buf = io.StringIO()
                with patch.dict(sys.modules, fake_mods), redirect_stderr(buf):
                    code = run.child_main(None, lambda _: entry_fn(inputs, outputs, test["launch"]))
                self.assertEqual(code, 1)
                self.assertNotIn(runner.COMPILE_ERROR_TAG, buf.getvalue())

    def test_launch_validation_rejects_drift(self):
        valid = dict(self.cases["ss-nn-fp16-fp32"]["launch"])
        with self.assertRaises(ValueError):
            runner.run_gemm({}, {}, {**valid, "case_id": "unknown-case"})
        with self.assertRaises(ValueError):
            runner.run_gemm({}, {}, {**valid, "transpose_a": True})
        with self.assertRaises(ValueError):
            runner.run_fragment_copy({}, {}, valid)

    def test_batch_isolation_continues_after_compile_error(self):
        # Verify gpurun.run.run_batch keeps executing later tests when an earlier test exits with COMPILE_ERROR_EXIT.
        two_tests = [self.cases["sr-nn-fp16-fp32"], self.cases["ss-nn-fp16-fp32"]]
        mini_batch = {**self.batch, "tests": two_tests}
        fake_env = {
            "python": "3.11.0",
            "os": "Linux",
            "kernel": "6.0",
            "nodes": 1,
            "versions": {"tilelang": "0.1.15+cuda.git35850c06"},
            "gpus": [{"name": "NVIDIA H800", "sm": 90}],
            "cuda": "12.6",
            "driver": "565.57.01",
        }

        def fake_run_test(test, _timeout, test_dir, _root, _mode):
            test_dir.mkdir(parents=True, exist_ok=True)
            if test["id"] == "sr-nn-fp16-fp32":
                (test_dir / "stderr.log").write_text(f"{runner.COMPILE_ERROR_TAG} for sr-nn-fp16-fp32\n")
                return {
                    "status": "compile_error",
                    "exit_code": run.COMPILE_ERROR_EXIT,
                    "repeats": 1,
                    "inputs": {},
                    "outputs": {},
                }
            return {"status": "ok", "repeats": 1, "inputs": {}, "outputs": {}}

        with TemporaryDirectory() as tmp:
            req_dir = Path(tmp) / "req"
            out_dir = Path(tmp) / "out"
            req_dir.mkdir()
            write_json(req_dir / "batch.json", mini_batch)
            with patch.object(run, "run_test", side_effect=fake_run_test), \
                    patch.object(run.platform_facts, "record"):
                rc = run.run_batch(req_dir, out_dir, env=fake_env, root=ROOT)
            self.assertEqual(rc, 0)
            manifest = json.loads((out_dir / "manifest.json").read_text())
            self.assertEqual(
                manifest["tests"],
                {"sr-nn-fp16-fp32": "compile_error", "ss-nn-fp16-fp32": "ok"},
            )
            self.assertTrue((out_dir / "DONE").is_file())


if __name__ == "__main__":
    unittest.main()
