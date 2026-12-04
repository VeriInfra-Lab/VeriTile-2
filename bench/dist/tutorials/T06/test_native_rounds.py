"""The loop must preserve its native int32 bank and the context owning it."""
import unittest

from check_sources import HERE, check_native_rounds


class NativeRounds(unittest.TestCase):
    def test_in_loop_bank_changes(self):
        call = '            barrier_all_on_stream(ctx.barrier, stream)'
        for suffix in ('', '-fixed'):
            source = (HERE / f'06-inter-node-reduce-scatter{suffix}.py').read_text()
            self.assertEqual(source.count(call), 1)
            check_native_rounds(source)
            for change in ('ctx.barrier.symm_barrier.fill_(0)', 'ctx.barrier = BarrierAllContext(True)'):
                with self.subTest(suffix=suffix, change=change):
                    altered = source.replace(call, f'            {change}\n{call}')
                    with self.assertRaisesRegex(ValueError, 'only at the native barrier call'):
                        check_native_rounds(altered)


if __name__ == '__main__':
    unittest.main()
