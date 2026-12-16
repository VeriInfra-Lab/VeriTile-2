"""End-to-end and single-edit controls for the unsigned operator set."""
import ast
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from . import mutate as m


class MutationTests(unittest.TestCase):
    def test_replay(self):
        with TemporaryDirectory() as folder:
            outputs = [Path(folder) / name for name in ("first", "second")]
            for path in outputs:
                cmd = [sys.executable, "-B", "-m", "scripts.eval.mutate", "--output", str(path)]
                subprocess.run(cmd, cwd=m.ROOT, check=True)
                subprocess.run(cmd + ["--check"], cwd=m.ROOT, check=True)
                self.assertEqual(path.read_bytes(), m.OUTPUT.read_bytes())
            outputs[1].write_bytes(b"[]")
            stale = subprocess.run(cmd + ["--check"], cwd=m.ROOT, capture_output=True)
            self.assertEqual(stale.returncode, 2)
            self.assertIn(b"stale", stale.stderr)

    def test_single_edit(self):
        # Undo exactly the named edit at the reviewed line. Any second change survives.
        consumer_wait = (
            "            token = dl.wait(\n"
            "                signal_ptr +\n"
            "                queue_offset,  # The base *Pointer* of signals at the current rank\n"
            "                1,  # The number of signals to wait\n"
            "                \"sys\",  # FIX 1: the flag is written by the peer GPU's producer\n"
            "                \"acquire\",  # The semantic of the wait\n"
            "                waitValue=queue_repeat * 2 + 1,  # The value expected\n"
            "            )  # This wait ensures that the corresponding position is full\n"
            "            queue_ptr = dl.consume_token(queue_ptr, token)\n"
        )
        sites = {
            ("remove-wait", m.TAIL): (31, "", "                    T.wait_ge(tail[0], 1)\n"),
            ("narrow-scope", m.QUEUE): (115, '"gpu"', '"sys"'),
            ("omit-fence", m.QUEUE): (168, "", '            __fence("acq_rel", "sys")\n'),
            ("noncoherent-load", m.TAIL): (32, ", nc=True", ""),
            ("stage-modulus", m.BARRIER): (43, "% num_stages)", "% 2)"),
            ("global-operand", m.GEMM): (63, ", b,", ", b_tile,"),
            ("weaken-release", m.TAIL): (28, 'sem="relaxed"', 'sem="release"'),
            ("remove-wait", m.QUEUE): (154, "", consumer_wait),
            ("omit-shmem-fence", m.QUEUE): (133, "", "            libshmem_device.fence()\n"),
        }
        variants = list(m.variants())
        self.assertCountEqual([(v[0], v[1]) for v in variants], [*sites, ("early-read", m.QUEUE)])
        for name, path, base, mutant, label, reason, status in variants:
            with self.subTest(name=name, path=path):
                ast.parse(mutant)
                original = (m.ROOT / path).read_text(encoding="utf-8")
                self.assertEqual(original, mutant if name == "stage-modulus" else base)
                self.assertNotEqual(base, mutant)
                expected = {"stage-modulus": "benign change", "omit-fence": m.SURVIVING,
                            "noncoherent-load": m.UNDETECTED, "omit-shmem-fence": m.SURVIVING}
                self.assertEqual(label, expected.get(name, "real defect"))
                self.assertTrue(reason.strip())
                expected_statuses = {
                    ("remove-wait", m.QUEUE): m.SIGNED_1625,
                    ("omit-shmem-fence", m.QUEUE): m.SIGNED_1626,
                }
                self.assertEqual(status, expected_statuses.get((name, path), m.STATUS))
                lines = mutant.splitlines(True)
                if name == "early-read":
                    self.assertEqual(path, m.QUEUE)
                    self.assertIn("data = tl.load(", lines[153])
                    self.assertIn("token = dl.wait(", lines[154])
                    lines.insert(162, lines.pop(153))
                else:
                    n, new, old = sites[(name, path)]
                    if new:
                        self.assertEqual(lines[n-1].count(new), 1)
                        lines[n-1] = lines[n-1].replace(new, old)
                    else:
                        lines.insert(n-1, old)
                self.assertEqual("".join(lines), base)
        records = json.loads(m.generate())
        queue_hashes = set()
        for record in records:
            self.assertTrue(record["mutation_patch"])
            key = (record["operator"], record["source"])
            expected_record_statuses = {
                ("remove-wait", m.QUEUE): "signed by the owner on 2026-12-15 under #1625",
                ("omit-shmem-fence", m.QUEUE): "signed by the owner on 2026-12-15 under #1626",
            }
            self.assertEqual(
                record["status"],
                expected_record_statuses.get(key, "signed by the owner on 2026-12-14 under #264"),
            )
            if record["source"] == m.QUEUE:
                queue_hashes.add(record["sha256"])
        self.assertEqual(len(records), 10)
        self.assertEqual(len(queue_hashes), 1)

    def test_bad_anchor(self):
        for source in ("absent", "twice twice"):
            with self.assertRaises(ValueError):
                m.replace_once(source, "twice", "edited")


if __name__ == "__main__":
    unittest.main()
