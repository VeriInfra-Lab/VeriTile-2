"""CPU tests for the E-TS5 audit of the actual E.2 Python sources."""
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import textwrap
import unittest

from . import mutate
from .audit_ets5 import audit


def kernel(*lines):
    return "with T.Kernel(1, threads=32):\n" + textwrap.indent("\n".join(lines), "    ") + "\n"


class SourceAudit(unittest.TestCase):
    def test_generated_mutant_and_original_through_cli(self):
        def check(path, status, output):
            result = subprocess.run([sys.executable, "-B", "-m", "scripts.eval.audit_ets5", str(path)],
                                    cwd=mutate.ROOT, text=True, capture_output=True)
            self.assertEqual((result.returncode, result.stdout, result.stderr), (status, output, ""))

        (record,) = [r for r in mutate.variants() if r[0] == "noncoherent-load"]
        _, path, base, mutant, classification, *_ = record
        self.assertEqual((path, classification), (mutate.TAIL, mutate.UNDETECTED))
        self.assertEqual(base, (mutate.ROOT / path).read_text(encoding="utf-8"))
        check(path, 0, "")
        with TemporaryDirectory() as tmp:
            edited = Path(tmp) / "a07.py"
            edited.write_text(mutant, encoding="utf-8")
            check(edited, 1, f"{edited}:32: E-TS5: noncoherent T.ld on data may overlap a peer write at line 27\n")

    def test_all_e2_sources(self):
        expected = {
            mutate.TAIL: ["remove-wait", "noncoherent-load", "weaken-release"],
            mutate.BARRIER: ["stage-modulus"],
            mutate.GEMM: ["global-operand"],
            mutate.QUEUE: ["narrow-scope", "omit-fence", "early-read", "remove-wait", "omit-shmem-fence"],
        }
        seen = []
        with TemporaryDirectory() as tmp:
            source = Path(tmp) / "source.py"
            for op, path, base, mutant, *_ in mutate.variants():
                seen.append((path, op))
                for label, text in [("original", base), (op, mutant)]:
                    with self.subTest(path=path, label=label):
                        source.write_text(text, encoding="utf-8")
                        result = subprocess.run(
                            [sys.executable, "-B", "-m", "scripts.eval.audit_ets5", str(source)],
                            cwd=mutate.ROOT, text=True, capture_output=True)
                        if path == mutate.QUEUE:  # T01 is Triton, outside E-TS5.
                            self.assertEqual((result.returncode, result.stdout), (2, ""))
                            self.assertIn("no T.Kernel found", result.stderr)
                        elif label == "noncoherent-load":
                            self.assertEqual(result.returncode, 1)
                            self.assertEqual(result.stderr, "")
                            self.assertEqual(result.stdout, f"{source}:32: E-TS5: noncoherent T.ld on data "
                                                           "may overlap a peer write at line 27\n")
                        else:
                            self.assertEqual((result.returncode, result.stdout, result.stderr), (0, "", ""))
        self.assertCountEqual(seen, [(p, op) for p, ops in expected.items() for op in ops])

    def test_a09_and_coherent_control(self):
        path = mutate.ROOT / "tests/dist_litmus/a09_nc_load_of_peer_written_word.py"
        source = path.read_text(encoding="utf-8")
        self.assertEqual(audit(source), ["27: E-TS5: noncoherent T.ld on word may overlap a peer write at line 24"])
        self.assertEqual(audit(source.replace("nc=True", "nc=False")), [])

    def test_kernel_boundary_and_reverse_direction(self):
        load = "T.ld(data[0], v, nc=True)"
        peer = "T.st(data[0], 42, dst_pe=1)"
        self.assertEqual(audit(kernel(peer) + kernel(load) + kernel(peer)), [])
        self.assertEqual(audit(kernel(load, "T.st(data[0], 42, dst_pe=-1)")), [])
        self.assertEqual(audit(kernel(load, "T.st(other[0], 42, dst_pe=1)")), [])
        self.assertTrue(audit(kernel(load, peer)))
        remote = "T.ld(data[0], v, nc=True, src_pe=0)"
        self.assertTrue(audit(kernel("data[0] = 42", remote)))
        self.assertTrue(audit(kernel("T.st(data[0], 42)", remote)))
        self.assertEqual(audit(kernel("T.st(data[0], 42)", remote.replace("src_pe=0", "src_pe=-1"))), [])

    def test_macro_writer_uses_the_actual_buffer(self):
        macro = "@T.macro\ndef send(dst):\n    T.st(dst[0], 42, dst_pe=1)\n"
        load = "T.ld(data[0], v, nc=True)"
        self.assertTrue(audit(macro + kernel("send(data)", load)))
        self.assertEqual(audit(macro + kernel("send(other)", load)), [])
        reader = "@T.macro\ndef read(src):\n    T.ld(src[0], v, nc=True)\n"
        self.assertTrue(audit(macro + reader + kernel("read(src=data)", "send(dst=data)")))

    def test_positional_and_conservative_controls(self):
        load = 'T.ld(data[0], v, "gpu", "weak", False, True)'
        for write in ('T.st(data[1], 42, "gpu", "weak", False, peer)',
                      "T.put_warp(src, T.address_of(data[0]), 4, 1)",
                      "T.put_block(src, T.address_of(data[0]), 4, 1)",
                      "T.multimem_st(src, data)", "T.atomic_add(data[0], 1, dst_pe=1)",
                      "T.atomic_addx2(data[0], 1, dst_pe=1)",
                      "T.atomic_addx2(data[0], 1, False, 1)",
                      "T.atomic_add(data[0], 1, None, False, False, False, 1)",
                      "T.copy(src, data, dst_pe=1)", "T.st(pointer(), 42, dst_pe=1)"):
            with self.subTest(write=write):
                self.assertTrue(audit(kernel(write, load)))
        for local in ("T.atomic_addx2(data[0], 1, dst_pe=-1)", "T.atomic_addx2(data[0], 1, True)",
                      "T.atomic_add(data[0], 1, None, True)"):
            self.assertEqual(audit(kernel(local, load)), [])
        self.assertTrue(audit(kernel("T.st(data[0], 42, dst_pe=1)", "T.ld(data[0], v, nc=flag)")))

    def test_unsupported_inputs_do_not_pass_silently(self):
        with self.assertRaisesRegex(ValueError, "no T.Kernel"):
            audit("T.ld(x, y, nc=True)")
        with self.assertRaisesRegex(ValueError, "unpacked arguments"):
            audit(kernel("T.ld(x, y, **flags)"))


if __name__ == "__main__":
    unittest.main()
