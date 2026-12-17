"""Gate the E.1 request, report links and CPU-only trigger counts for #147."""
from pathlib import Path
import subprocess
import sys
import unittest


class MutantTableTests(unittest.TestCase):
    def test_request_and_counts(self):
        script = Path(__file__).with_name('mutant_table.py')
        for option in ('--check', '--self-test'):
            with self.subTest(option=option):
                result = subprocess.run([sys.executable, '-B', str(script), option],
                                        text=True, capture_output=True)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
