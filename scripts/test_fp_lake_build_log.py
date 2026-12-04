"""lake_build_log reads a module's messages from its Lake trace, and never from a synthetic one."""
import json
from pathlib import Path
import tempfile
import unittest

from lake_build_log import logged


class LakeBuildLogTests(unittest.TestCase):
    def trace(self, **fields):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / 'Module.trace'
        path.write_text(json.dumps(fields))
        return path

    def test_a_synthetic_trace_is_rejected(self):
        # Lake writes this for an artifact restored from its cache: no messages were recorded.
        with self.assertRaisesRegex(AssertionError, 'synthetic'):
            logged(self.trace(synthetic=True, log=[]))

    def test_report_lines_get_their_indent_back(self):
        log = [{'level': 'trace', 'message': '.> lean M.lean'},
               {'level': 'info', 'message': 'M.lean:3:0: FP assumptions used by t:'},
               {'level': 'info', 'message': 'M.lean:3:0: none'},
               {'level': 'info', 'message': 'M.lean:3:0: Strict model certificates used by t:'},
               {'level': 'info', 'message': 'M.lean:3:0: model: m\n    certificate: c'},
               {'level': 'info', 'message': 'M.lean:4:0: t: axiom footprint ok'},
               {'level': 'warning', 'message': 'M.lean:5:8: unused variable `x`'}]
        self.assertEqual(logged(self.trace(synthetic=False, log=log)), [
            ('M.lean:3:0', 'info', 'FP assumptions used by t:'),
            ('M.lean:3:0', 'info', '  none'),
            ('M.lean:3:0', 'info', 'Strict model certificates used by t:'),
            ('M.lean:3:0', 'info', '  model: m\n    certificate: c'),
            ('M.lean:4:0', 'info', 't: axiom footprint ok'),
            ('M.lean:5:8', 'warning', 'unused variable `x`')])


if __name__ == '__main__':
    unittest.main()
