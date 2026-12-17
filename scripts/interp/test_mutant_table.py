"""Gate the E.1 request, report links and CPU-only trigger counts for #147."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
for _directory in (ROOT, ROOT / 'scripts'):
    if str(_directory) not in sys.path:
        sys.path.insert(0, str(_directory))

from scripts.interp import mutant_table  # noqa: E402


class MutantTableTests(unittest.TestCase):
    def test_request_and_counts(self):
        script = Path(__file__).with_name('mutant_table.py')
        for option in ('--check', '--self-test'):
            with self.subTest(option=option):
                result = subprocess.run([sys.executable, '-B', str(script), option],
                                        text=True, capture_output=True)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_run_mutant_rejects_tampered_triton_dist_utils(self):
        batch = mutant_table.build_batch()
        launch = batch['tests'][1]['launch']
        with tempfile.TemporaryDirectory() as tmp:
            tampered = Path(tmp) / 'utils.py'
            tampered.write_bytes(b'# tampered triton_dist/utils.py\n')
            td_pkg = types.ModuleType('triton_dist')
            td_pkg.utils = lambda *_a, **_k: (_ for _ in ()).throw(
                AssertionError('parent attribute must not shadow triton_dist.utils')
            )
            td_utils = types.ModuleType('triton_dist.utils')
            td_utils.__file__ = str(tampered)
            td_utils.NVSHMEM_SIGNAL_DTYPE = 'int64'
            td_utils.initialize_distributed = mock.Mock(
                side_effect=AssertionError('entered distributed init after bypassed verify_pinned_module')
            )
            td_utils.finalize_distributed = mock.Mock()
            td_utils.nvshmem_barrier_all_on_stream = mock.Mock()
            td_utils.nvshmem_create_tensor = mock.Mock()
            td_utils.nvshmem_free_tensor_sync = mock.Mock()
            with mock.patch.dict(sys.modules, {'torch': mock.Mock(), 'triton_dist': td_pkg,
                                               'triton_dist.utils': td_utils}), \
                    mock.patch.dict(os.environ, {'LOCAL_WORLD_SIZE': '2'}), \
                    mock.patch.object(
                        mutant_table.harness, 'definitions',
                        side_effect=AssertionError('loaded mutant kernel after bypassed verify_pinned_module'),
                    ):
                with self.assertRaisesRegex(
                    ValueError,
                    r'installed triton_dist/utils\.py differs from Triton-distributed 7908e4ea',
                ):
                    mutant_table.run_mutant(
                        0, 2,
                        {'send0': object()},
                        {'received': object(), 'signal': mock.Mock()},
                        launch,
                    )
            td_utils.initialize_distributed.assert_not_called()
