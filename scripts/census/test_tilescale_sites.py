"""Exercise the TileScale census without requiring an upstream checkout."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts.census import check_tilescale_sites as census


DISPATCH = """T.ld(x, scope="sys", sem="acquire")
T.sync_threads(1, 32)
T.put_warp(T.address_of(x), T.address_of(y), n)
T.sync_threads()
"""
TABLE = """| `ld` D 1 | system-scope acquire load | A8 |
| `sync_threads(id,count)` D 2 | named phase |
| `put_warp` D 3 | copy |
| `address_of` D 3, 3 | both address operands |
| `sync_threads` D 4 | whole block |
## Additional calls in the A4 interface
"""


class TileScaleSitesTest(unittest.TestCase):
    def source(self, dispatch=DISPATCH):
        prefix = f"{census.PIN}:{census.DIRECTORY}/"
        blobs = {prefix + "dispatch.py": dispatch.encode(),
                 prefix + "combine.py": b"", prefix + "get_dispatch_layout.py": b""}
        with patch.object(census.subprocess, "check_output",
                          side_effect=lambda args: blobs[args[-1]]):
            return census.source_sites(Path("tilescale"))

    def table(self, text):
        with TemporaryDirectory() as directory:
            table = Path(directory) / "table.md"
            table.write_text(text)
            return census.table_sites(table)

    def test_table_matches_scopes_barrier_forms_and_both_addresses(self):
        sites = self.source()
        self.assertEqual(sites, self.table(TABLE))
        self.assertEqual(sites["D", 3, "address_of", ""], 2)
        self.assertEqual(sites["D", 2, "sync_threads(id,count)", ""], 1)
        self.assertEqual(sites["D", 4, "sync_threads", ""], 1)
        self.assertNotEqual(sites, self.table(TABLE.replace("D 3, 3", "D 3")))

    def test_system_row_requires_a8(self):
        with self.assertRaisesRegex(ValueError, "missing A8"):
            self.table(TABLE.replace("A8", "A1"))

    def test_free_standing_address_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "not a put_warp address"):
            self.source(DISPATCH + "T.address_of(other)\n")
