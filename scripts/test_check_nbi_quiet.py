"""The NBI-without-quiet lint (#1526) on synthetic D2-shaped sources and on the real list."""
from pathlib import Path
import subprocess
import tempfile
import unittest

from check_nbi_quiet import GATED, ROOT, allowlist, check, sites

D2 = GATED[0]
# the D2:284-291 shape: a get loop, then the function ends with no quiet()
REFUSED = """
def all_to_all_v_2d_kernel(pid, num_pid, nsplits, peer):
    for idx in range(pid, nsplits, num_pid):
        libshmem_device.getmem_nbi_block(recv + idx, send + idx, n, peer)
"""
QUIET = REFUSED + "    libshmem_device.quiet()\n"


class NbiQuiet(unittest.TestCase):
    def tree(self, files):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        for relative, text in files.items():
            (root / relative).parent.mkdir(parents=True, exist_ok=True)
            (root / relative).write_text(text)
        return root

    def test_unlisted_d2_site_without_quiet_is_refused(self):
        problems, hits = check(self.tree({D2: REFUSED}), {})
        self.assertEqual(hits, [(D2, 4, "all_to_all_v_2d_kernel", "getmem_nbi_block")])
        self.assertEqual(len(problems), 1, problems)
        self.assertRegex(problems[0], r"all_to_all_vdev_2d_offset\.py:4: unlisted NBI site .* all_to_all_v_2d_kernel")

    def test_quiet_after_the_loop_passes(self):
        self.assertEqual(check(self.tree({D2: QUIET}), {}), ([], []))

    def test_stale_entry_fails_and_other_files_only_report(self):
        other = "bench/dist/x/k.py"
        listed = {(D2, "all_to_all_v_2d_kernel", "getmem_nbi_block"): "test"}
        problems, hits = check(self.tree({D2: QUIET, other: REFUSED}), listed)
        self.assertEqual(hits, [(other, 4, "all_to_all_v_2d_kernel", "getmem_nbi_block")])
        self.assertEqual(problems, [f"{D2}: listed NBI site in all_to_all_v_2d_kernel (getmem_nbi_block) not found"])

    def test_paths(self):
        put = "    libshmem_device.putmem_nbi_block(d, s, n, p)\n"
        cases = {
            "quiet on one branch only": "def k(c):\n" + put + "    if c:\n        libshmem_device.quiet()\n",
            "return before quiet": "def k(c):\n" + put + "    if c:\n        return\n    libshmem_device.quiet()\n",
            "break skips quiet": "def k(c):\n    for i in r:\n    " + put + "        if c:\n            break\n"
                                 "        libshmem_device.quiet()\n",
            "barrier is not quiet": "def k():\n" + put + "    libshmem_device.barrier_all_block()\n",
        }
        for label, text in cases.items():
            with self.subTest(label):
                self.assertEqual([s[2] for s in sites(text)], ["putmem_nbi_block"])
        self.assertEqual(sites("def k(c):\n" + put + "    if c:\n        libshmem_device.quiet()\n"
                               "    else:\n        libshmem_device.quiet()\n"), [])

    def test_real_list_matches(self):
        problems, _ = check(ROOT, allowlist(ROOT / "scripts/nbi-quiet-d2.tsv"))
        self.assertEqual(problems, [])


if __name__ == "__main__":
    unittest.main()
