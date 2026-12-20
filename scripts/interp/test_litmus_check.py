"""Exercise the development CLI with synthetic protocol files, never GPU evidence."""
from collections import Counter
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from interp import litmus_check as litmus, tensorfile

SHA = "a" * 40


def write(path, data):
    path.write_text(json.dumps(data))


class CheckLitmus(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.bundle = Path(tmp.name)
        (self.bundle / "DONE").touch()
        write(self.bundle / "manifest.json", dict(protocol=1, batch_id="dist-litmus-001", mode="dist",
              request_commit=SHA, limits_exceeded=[], env_mismatch=[], tests=dict.fromkeys(litmus.MODEL, "ok")))
        write(self.bundle / "env.json", dict(gpus=[dict(sm=90)] * 2, nodes=1, cuda="12", driver="1",
              python="3.11", versions=dict(torch="2", triton="3", triton_dist="git7908e4e",
              nvshmem_library="3", nvshmem_bindings="3")))
        self.emit("LIT-b01", [42, 42, 42])
        self.emit("LIT-b02", [0, 42, 0])

    def emit(self, name, values, sentinel=-2147483648):
        case = self.bundle / name
        counts = {k: Counter() for k in litmus.KEYS}
        runs = []
        for value in values:
            outputs = {}
            for key, word in zip(litmus.KEYS, [sentinel, value], strict=True):
                tensor = tensorfile.Tensor("int32", (1,), struct.pack("<i", word))
                path = case / "out" / key / (tensor.sha256() + ".tensor")
                path.parent.mkdir(parents=True, exist_ok=True)
                digest = tensorfile.write(path, tensor)
                counts[key][digest] += 1
                outputs[key] = digest
            runs.append(dict(rank_status=["ok", "ok"], status="ok", exit_code=0, outputs=outputs))
        transport = dict(names=["P2P"], reach=[[1], [1]], bitmap=1)
        facts = dict(devices=[0, 1], nvlink={"0->1": 4, "1->0": 4},
                     cudaDevP2PAttrNativeAtomicSupported={"0->1": True, "1->0": True},
                     nvshmem_transport=[[transport, transport]] * 3)
        write(case / "meta.json", dict(status="ok", runs=runs, distinct=counts, platform=facts,
              inputs={}, ranks=2, launcher="triton-dist", repeats=3))

    def cli(self, code, commit=SHA):
        result = subprocess.run([sys.executable, "-B", litmus.__file__, self.bundle,
                                 "--request-commit", commit], capture_output=True, text=True)
        self.assertEqual(result.returncode, code, result.stderr + result.stdout)
        if code == 2:
            self.assertFalse(result.stdout)
            self.assertNotIn("Traceback", result.stderr)
        return result.stdout

    def test_cli_and_outside(self):
        table = self.cli(0)
        self.assertIn("42 × 3 | PASS", table)
        self.assertIn("0 × 2, 42 × 1 | race, observations only", table)
        self.emit("LIT-b01", [42, 41, 42])
        self.assertIn("41 × 1, 42 × 2 | ESCALATE [41]", self.cli(1))

    def test_environment_and_metadata(self):
        self.cli(2, "b" * 40)
        path = self.bundle / "LIT-b01/meta.json"
        for edit in (lambda m: m["platform"]["cudaDevP2PAttrNativeAtomicSupported"].update({"1->0": False}),
                     lambda m: m.pop("platform"), lambda m: m["runs"].pop(),
                     lambda m: m["runs"][0].update(rank_status=["ok", "timeout"]),
                     lambda m: m["distinct"].clear()):
            m = json.loads(path.read_text())
            edit(m)
            write(path, m)
            self.cli(2)
            self.emit("LIT-b01", [42] * 3)

    def test_damage(self):
        tensor, = (self.bundle / "LIT-b01/out/rank1/out").glob("*.tensor")
        tensor.write_bytes(tensor.read_bytes()[:-1])
        self.cli(2)
        self.emit("LIT-b01", [42] * 3)
        (self.bundle / "DONE").unlink()
        self.cli(2)

    def test_sentinel(self):
        old, = (self.bundle / "LIT-b01/out/rank0/out").glob("*.tensor")
        old.unlink()
        self.emit("LIT-b01", [42] * 3, sentinel=0)
        self.cli(2)


if __name__ == "__main__":
    unittest.main()
