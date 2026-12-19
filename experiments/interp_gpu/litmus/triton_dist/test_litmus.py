"""Exercise the runner and source bindings without a GPU."""
from hashlib import sha256
from pathlib import Path
import sys
import unittest
from unittest.mock import MagicMock, call, patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
from gpurun import run
from scripts.bench import jit_correspondence

BATCH = ROOT / 'experiments/interp_gpu/batches/dist-litmus-001'
SIG = dict(pointers=[['queue_ptr', 'i32'], ['signal_ptr', 'i64'], ['out_ptr', 'i32']],
           scalars=[], constexpr=[])


class Litmus(unittest.TestCase):
    def test_source(self):
        lean = (HERE / 'Kernels.lean').read_text()
        for n, name in enumerate(('notify_wait_system', 'notify_wait_device_scope_two_ranks'), 1):
            source = (ROOT / f'tests/dist_litmus/b0{n}_{name}.py').read_text()
            def check(text):
                return jit_correspondence.check(text, lean, name, name, 'signature', SIG)
            self.assertEqual(check(source)['status'], 'PASS')
            with self.assertRaises(ValueError):
                check(source.replace('"acquire"', '"relaxed"'))

    def test_launch(self):
        tests = run.load_batch(BATCH)['tests']
        self.assertEqual([t['id'] for t in tests], ['LIT-b01', 'LIT-b02'])
        for t in tests:
            self.assertEqual(t['launch'], {'case': t['id']})
            self.assertEqual((t['ranks'], t['launcher']), (2, 'triton-dist'))
            self.assertEqual(t['outputs'], [dict(name='out', shape=[1], dtype='int32', sentinel='0x80000000')])
            for rank in range(2):
                torch, td, triton = MagicMock(), MagicMock(), MagicMock()
                utils = td.utils
                q, flag, out = MagicMock(), MagicMock(), MagicMock()
                utils.nvshmem_create_tensor.side_effect = [q, flag]
                group = utils.initialize_distributed.return_value
                group.rank.return_value = rank
                group.size.return_value = 2
                kernel = MagicMock()
                td.jit.return_value = kernel
                modules = {'torch': torch, 'triton': triton, 'triton.language': triton.language,
                           'triton_dist': td, 'triton_dist.utils': utils, 'triton_dist.language': td.language}
                with patch.dict(sys.modules, modules):
                    launch = run.load_entry(t['entry'], ROOT)
                    utils.__file__ = __file__
                    with self.assertRaisesRegex(ValueError, 'triton_dist/utils.py differs'):
                        launch(rank, 2, {}, {'out': out}, t['launch'])
                    utils.initialize_distributed.assert_not_called()
                    td.jit.assert_not_called()
                    digest = sha256(Path(__file__).read_bytes()).hexdigest()
                    with patch.dict(launch.__globals__, UTILS_SHA256=digest):
                        launch(rank, 2, {}, {'out': out}, t['launch'])
                expected = 'notify_wait_system' if t['id'] == 'LIT-b01' else 'notify_wait_device_scope_two_ranks'
                self.assertEqual(td.jit.call_args.args[0].__name__, expected)
                q.fill_.assert_called_once_with(0)
                flag.fill_.assert_called_once_with(0)
                kernel.__getitem__.assert_called_once_with((1,))
                kernel.__getitem__.return_value.assert_called_once_with(q, flag, out, num_warps=1)
                self.assertEqual(utils.nvshmem_barrier_all_on_stream.call_count, 2)
                self.assertEqual(utils.nvshmem_free_tensor_sync.call_args_list, [call(flag), call(q)])
                utils.finalize_distributed.assert_called_once_with()


if __name__ == '__main__':
    unittest.main()
