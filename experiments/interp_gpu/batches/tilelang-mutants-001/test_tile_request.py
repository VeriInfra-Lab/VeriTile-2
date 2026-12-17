"""CPU checks for the actual four manifests, launch adapters, and bundle judge."""
from contextlib import redirect_stderr
import inspect
import io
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
from gpurun.test_tilelang_gemm import Language, Matrix
from interp import tensorfile
from interp.compare import decode
import tile_request
import judge

SHA = "a" * 40


def matrix(t):
    values = decode(t)[0]
    return Matrix(t.shape, lambda i, j: values[i * t.shape[1] + j])


def tensor(m, blank):
    values = [x for row in m.rows for x in row]
    return tensorfile.Tensor("fp16", m.shape, struct.pack(f"<{len(values)}e", *values))


def modules():
    lang = Language()
    lang.__file__ = __file__
    lang.float16, lang.float32 = "float16", "float32"
    tile = ModuleType("tilelang")
    tile.language = lang
    tile.compile = lambda kernel: kernel
    return {"tilelang": tile, "tilelang.language": lang,
            "torch": SimpleNamespace(cuda=SimpleNamespace(synchronize=lambda: None))}


class TileRequestTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.batch = run.load_batch(HERE)
        cls.cases = {t["id"]: t for t in cls.batch["tests"]}

    def test_request(self):
        batch, patches = tile_request.request()
        self.assertEqual(batch, self.batch)
        self.assertEqual((HERE / "entries.diff").read_text(), patches)
        self.assertEqual(list(self.cases), [f"{op}/{v}" for op in ("stage-modulus", "global-operand")
                                            for v in ("control", "mutant")])
        with patch.object(tile_request, "E1", "0" * 64), self.assertRaises(ValueError):
            tile_request.request()
        launch = self.cases["global-operand/mutant"]["launch"]
        with self.assertRaises(ValueError):
            tile_request.run({}, {}, dict(launch, entry_sha256="0" * 64))

    def test_child(self):
        # Exercise gpurun input generation, spec, entry loader, sentinel and reference.
        # Only Torch storage, TileLang compilation and hardware are replaced.
        for name, test in self.cases.items():
            with self.subTest(name=name), TemporaryDirectory() as tmp:
                work = Path(tmp)
                self.assertTrue(all(c["match"] for c in run.write_inputs(test, work).values()))
                write_json(work / "spec.json", dict(test=test, mode="compare", root=str(ROOT)))
                fake = modules()
                lang = fake["tilelang.language"]

                def stage(fn):
                    def compile_stage(a, b, *blocks):
                        self.assertEqual(blocks, (128, 128, 64))
                        self.assertEqual((a.shape, b.shape), ((128, 256), (256, 128)))
                        modulus = "2" if name.endswith("/control") else "num_stages"
                        self.assertIn("parity=(ko // num_stages) % " + modulus + ")", inspect.getsource(fn))
                        return lambda x, y: x @ y
                    return SimpleNamespace(compile=compile_stage)

                fake["tilelang"].jit = stage
                with patch.dict(sys.modules, fake), patch.object(run, "to_torch", matrix), \
                        patch.object(run, "from_torch", tensor), patch.object(lang, "gemm", wraps=lang.gemm) as gemm:
                    run.child(work)
                    if name.startswith("global"):
                        b = gemm.call_args.args[1]
                        self.assertEqual(b is lang.allocations[1][1], name.endswith("/control"))
                        self.assertEqual(lang.allocations[0][1].rows[-1], [0] * 32)
                out = tensorfile.read(work / "out/out.tensor")
                self.assertEqual(out, tensorfile.read(work / "ref/out.tensor"))
                self.assertTrue(all(tensorfile.written_mask(out, "0x7e01")))

    def test_protocol_status(self):
        test = self.cases["global-operand/mutant"]
        fake = modules()
        call = run.load_entry(test["entry"], ROOT)
        def fail(*args):
            raise ValueError("probe failure")
        def child(_):
            call({"a": None, "b": Matrix((32, 128))}, {"out": Matrix((63, 128))}, test["launch"])
        with patch.dict(sys.modules, fake), redirect_stderr(io.StringIO()) as log:
            fake["tilelang"].compile = fail
            self.assertEqual(run.child_main(None, child), run.COMPILE_ERROR_EXIT)
            self.assertIn("E1CompileRejected: TileLang preparation failed", log.getvalue())
            fake["tilelang"].compile = lambda kernel: fail
            self.assertEqual(run.child_main(None, child), 1)

    def bundle(self, raw, changes, *, tagged=True):
        statuses = {}
        for name, test in self.cases.items():
            path = raw / name
            status, out, ref = changes.get(name, ("ok", 1, 1))
            statuses[name] = status
            inputs = {s["name"]: dict(match=True, sha256=s["sha256"], expected_sha256=s["sha256"])
                      for s in test["inputs"]}
            meta = dict(status=status, inputs=inputs, outputs={}, repeats=1,
                        platform=dict(devices=[0], cudaDevP2PAttrNativeAtomicSupported={},
                                      nvlink={}, nvshmem_transport=None))
            path.mkdir(parents=True)
            if status == "ok":
                shape = test["outputs"][0]["shape"]
                for kind, value in (("out", out), ("ref", ref)):
                    file = kind + "/out.tensor"
                    (path / kind).mkdir()
                    data = struct.pack("<e", value) * tensorfile.count(shape)
                    t = tensorfile.Tensor("fp16", shape, data)
                    meta["outputs"][file] = tensorfile.write(path / file, t)
            if status == "compile_error":
                meta["exit_code"] = run.COMPILE_ERROR_EXIT
                message = "E1CompileRejected: TileLang preparation failed" if tagged else "OtherCompileError"
                (path / "stderr.log").write_text(message + "\n")
            write_json(path / "meta.json", meta)
        write_json(raw / "manifest.json", dict(batch_id=tile_request.BATCH, protocol=1, mode="compare",
                   env_mismatch=[], limits_exceeded=[], request_commit=SHA, tests=statuses))
        write_json(raw / "env.json", dict(gpus=[dict(sm=90)], versions=dict(tilelang="git35850c0")))
        (raw / "DONE").touch()

    def cli(self, changes, code, commit=SHA, *, tagged=True):
        with TemporaryDirectory() as tmp:
            self.bundle(Path(tmp), changes, tagged=tagged)
            cmd = [sys.executable, "-B", str(HERE / "judge.py"), tmp, "--request-commit", commit]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(proc.returncode, code, proc.stderr)
            if code != 2:
                return json.loads(proc.stdout)["rows"]

    def test_judgments(self):
        self.assertEqual(self.cli({}, 0)["stage-modulus"]["triggers"], 0)
        rows = self.cli({"stage-modulus/mutant": ("ok", 2, 1),
                         "global-operand/mutant": ("compile_error", None, None)}, 1)
        self.assertEqual(rows["stage-modulus"]["status"], "numerical_trigger")
        self.assertEqual(rows["stage-modulus"]["triggers"], 1)
        rejected = rows["global-operand"]
        self.assertEqual((rejected["status"], rejected["compared"], rejected["triggers"]),
                         ("compile_rejected", 0, None))
        rows = self.cli({"stage-modulus/control": ("ok", 2, 1),
                         "global-operand/mutant": ("runtime_error", None, None)}, 1)
        self.assertEqual(rows["stage-modulus"]["status"], "control_failed")
        self.assertEqual(rows["global-operand"]["status"], "runtime_error")
        self.cli({}, 2, "b" * 40)

    def test_ambiguous(self):
        # All three numbers are exact FP16 values. The tolerance at 1 is 0.02.
        rows = self.cli({"stage-modulus/control": ("ok", 1 + 1/64, 1),
                         "stage-modulus/mutant": ("ok", 1 + 2/64, 1)}, 1)
        row = rows["stage-modulus"]
        self.assertTrue(row["control"]["vs_torch"]["passed"])
        self.assertTrue(row["vs_control"]["passed"])
        self.assertFalse(row["mutant"]["vs_torch"]["passed"])
        self.assertEqual((row["status"], row["compared"], row["triggers"]), ("ambiguous", 0, None))

    def test_reference_drift(self):
        row = self.cli({"global-operand/mutant": ("ok", 2, 2)}, 1)["global-operand"]
        self.assertTrue(row["mutant"]["vs_torch"]["passed"])
        self.assertEqual((row["status"], row["compared"], row["triggers"]), ("reference_drift", 0, None))

    def test_untagged(self):
        rows = self.cli({"global-operand/mutant": ("compile_error", None, None)}, 1, tagged=False)
        row = rows["global-operand"]
        self.assertEqual((row["status"], row["compared"], row["triggers"]), ("compile_error", 0, None))

    def test_reject_incomplete(self):
        # Avoid regenerating four large tensors for every damaged copy.
        pinned = tile_request.request()
        with TemporaryDirectory() as tmp, patch.object(tile_request, "request", return_value=pinned):
            raw = Path(tmp)
            self.bundle(raw, {})
            directory = raw / "stage-modulus/mutant"
            path = directory / "meta.json"
            meta = json.loads(path.read_text())
            for field in ("platform", "inputs", "outputs"):
                with self.subTest(field=field):
                    write_json(path, {**meta, field: {}})
                    with self.assertRaises(ValueError):
                        judge.judge(raw, SHA)
            write_json(path, meta)
            (directory / "out/out.tensor").write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "sha256"):
                judge.judge(raw, SHA)
            (raw / "DONE").unlink()
            with self.assertRaisesRegex(ValueError, "incomplete"):
                judge.judge(raw, SHA)


if __name__ == "__main__":
    unittest.main()
