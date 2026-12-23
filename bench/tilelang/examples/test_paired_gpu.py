"""CPU protocol and judge tests. Temporary bundles are synthetic, never GPU evidence."""
from contextlib import nullcontext
import importlib.util
import json
import math
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from paired_gpu import B, BATCHES, D, DEPTH, ITERS, M, N, PAIRS, ROOT, S, TAU, V36, WIDTH, request
from judge_paired import judge, reference
from gpurun import run
from gpurun import env
from interp import gen_inputs, tensorfile
from interp.compare import decode


class Buffer(dict):
    def __init__(self, shape, dtype, values=()):
        super().__init__()
        self.shape = shape
        for i, x in enumerate(values):
            self[i] = x

    def flat(self, idx):
        if not isinstance(idx, tuple):
            return idx
        out = 0
        for i, n in zip(idx, self.shape, strict=True):
            if not 0 <= i < n:
                raise IndexError((idx, self.shape))
            out = out * n + i
        return out

    def __setitem__(self, idx, val):
        super().__setitem__(self.flat(idx), val)

    def __getitem__(self, idx):
        return super().__getitem__(self.flat(idx))


def run_python(test):
    """Exercise each serial body in Python. These stubs do not compile or emulate a GPU."""
    args = test["launch"]
    lang = SimpleNamespace(
        float32="fp32", bfloat16="bf16", empty=Buffer, alloc_local=Buffer, alloc_fragment=Buffer,
        serial=range, if_then_else=lambda c, x, y: x if c else y, exp2=lambda x: 2.0 ** x,
        log2=math.log2,
        reduce_max=lambda src, dst, dim, clear: dst.update({0: max(src.values())}),
        reduce_sum=lambda src, dst, dim, clear: dst.update({0: sum(src.values())}))
    package = SimpleNamespace(language=lang, PassConfigKey=SimpleNamespace(TL_ENABLE_FAST_MATH="fast"),
                              jit=lambda pass_configs: lambda fn: fn)
    spec = importlib.util.spec_from_file_location("candidate", ROOT / args["source_path"])
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {"tilelang": package, "tilelang.language": lang}):
        spec.loader.exec_module(module)
    tensors = [Buffer(t["shape"], t["dtype"], decode(gen_inputs.generate(
        t["dtype"], t["shape"], t["gen"]))[0]) for t in test["inputs"]]
    hc = args["family"] in (DEPTH, WIDTH)
    if hc:
        tensors.append([TAU])
    tensors.append([0. if args["control"] else math.log2(math.e), math.log(2.)])
    dims = (M, S, N, D, ITERS) if args["op"].startswith("matrix") else ((M,) if hc else (M, B))
    expected, = test["outputs"]
    size = math.prod(expected["shape"][1:])
    data = bytearray()
    for rank in range(M):
        lang.Kernel = lambda grid, threads: nullcontext(rank)
        dst = getattr(module, args["op"])(*tensors, *dims)
        if dst.shape != expected["shape"] or set(dst) != set(range(rank * size, (rank + 1) * size)):
            raise AssertionError("wrong output shape or write footprint")
        for i in sorted(dst):
            data.extend(gen_inputs.encode_float(expected["dtype"], dst[i]))
    return tensorfile.Tensor(expected["dtype"], expected["shape"], bytes(data))


COMMIT = "a" * 40


def fixture(path, family, lang, wrong_base=True):
    batch = request(family, lang)
    if run.load_batch(BATCHES / batch["batch_id"]) != batch:
        raise ValueError("manifest drift")
    path.mkdir(exist_ok=True)
    (path / "DONE").touch()
    module, version, _ = env.PINS[lang]
    (path / "env.json").write_text(json.dumps(dict(gpus=[dict(sm=90)], versions={module: version})))
    status = {}
    for test in batch["tests"]:
        folder = path / test["id"]
        (folder / "out").mkdir(parents=True, exist_ok=True)
        out = reference(test, wrong_base and lang == "tilelang" and test["launch"]["control"])
        hashes = {"out/y.tensor": tensorfile.write(folder / "out/y.tensor", out)}
        checks = run.write_inputs(test, folder)
        status[test["id"]] = "ok"
        meta = dict(inputs=checks, outputs=hashes, status="ok", repeats=1,
                    compile_options=test["launch"]["compile_options"],
                    platform=dict(devices=[0], nvlink={}, cudaDevP2PAttrNativeAtomicSupported={},
                                  nvshmem_transport=None))
        (folder / "meta.json").write_text(json.dumps(meta))
    manifest = dict(protocol=1, mode="compare", batch_id=batch["batch_id"], request_commit=COMMIT,
                    limits_exceeded=[], env_mismatch=[], tests=status)
    (path / "manifest.json").write_text(json.dumps(manifest))


class Paired(unittest.TestCase):
    def test_serial_sources(self):
        # Serial stubs do not implement shared-memory reductions or MMA.
        for family in PAIRS.keys() - {V36}:
            for test in request(family, "tilelang")["tests"]:
                with self.subTest(family=family, case=test["id"]):
                    self.assertEqual(run_python(test), reference(test, test["launch"]["control"]))

    def test_v36_launch(self):
        """Execute both public entries up to each JIT call, without a GPU."""
        for frontend in ("triton", "tilelang"):
            for test in request(V36, frontend)["tests"]:
                launch = test["launch"]
                gemm = launch["op"] == "gemm"
                fn, out = MagicMock(), MagicMock()
                jit = SimpleNamespace(jit=lambda f: fn, language=SimpleNamespace(constexpr=int))
                tile = SimpleNamespace(jit=lambda pass_configs: lambda f: fn, language=object(),
                                       PassConfigKey=SimpleNamespace(TL_ENABLE_FAST_MATH="fast"))
                torch = SimpleNamespace(bfloat16="bf16", tensor=lambda xs, **kw: xs[0])
                inputs = {i["name"]: i["name"] for i in test["inputs"]}
                modules = {"torch": torch, "triton": jit, "triton.language": jit.language,
                           "tilelang": tile, "tilelang.language": tile.language}
                fn.compile.return_value.return_value = out
                with patch.dict(sys.modules, modules):
                    run.load_entry(test["entry"], ROOT)(inputs, {"y": out}, launch)
                scale = 0. if frontend == "tilelang" and launch["control"] else math.log2(math.e)
                args = ("x0", "x1" if gemm else scale)
                if frontend == "tilelang":
                    dims = (64, 192, 64, 32, 64, 32, 2) if gemm else (4, 128)
                    fn.compile.assert_called_once_with(*args, *dims)
                    fn.compile.return_value.assert_called_once_with(*args)
                    out.copy_.assert_called_once_with(out)
                else:
                    fn.__getitem__.assert_called_once_with((3, 2) if gemm else (4,))
                    dims = (192, 64, 32, 64, 32, 2) if gemm else (128,)
                    fn.__getitem__.return_value.assert_called_once_with(
                        *args, out, *dims, enable_fp_fusion=False)

    def test_judgments(self):
        for family in PAIRS:
            with self.subTest(family=family), tempfile.TemporaryDirectory() as tmp:
                a, b = Path(tmp) / "tilelang", Path(tmp) / "triton"
                fixture(a, family, "tilelang")
                fixture(b, family, "triton")
                result = judge(family, a, b, COMMIT)
                self.assertTrue(all(row["passed"] for row in result.values()))
                self.assertEqual(sum(row["expected_disagreement"] for row in result.values()), 1)
                fixture(a, family, "tilelang", wrong_base=False)
                self.assertEqual(sum(not row["passed"] for row in judge(family, a, b, COMMIT).values()), 1)
                with self.assertRaises(ValueError):
                    judge(family, a, b, "b" * 40)
                target = next(a.glob("*/normal/out/y.tensor"))
                data = tensorfile.read(target)
                tensorfile.write(target, tensorfile.filled(data.dtype, data.shape))
                with self.assertRaisesRegex(ValueError, "output pin"):
                    judge(family, a, b, COMMIT)

    def test_bad_launch_before_compilation(self):
        for family in PAIRS:
            for lang in ("tilelang", "triton"):
                for test in request(family, lang)["tests"]:
                    launch = dict(test["launch"], source_sha256="0" * 64)
                    with self.assertRaisesRegex(ValueError, "source pin"):
                        run.load_entry(test["entry"], ROOT)({}, {}, launch)


if __name__ == "__main__":
    unittest.main()
