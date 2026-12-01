"""Source correspondence of a Triton-distributed kernel declared with @triton_dist.jit.

The fixtures are the Tutorial 02 files of pull request #848 (head fa4a2b6ae).
"""
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.bench import jit_correspondence
from scripts.bench.check_body_corpus import jit_functions

FIXTURES = ROOT / 'scripts/fixtures/triton_dist_jit'
SOURCES = ['02-intra-node-allgather.py.txt', '02-intra-node-allgather-fixed.py.txt']
LEAN = (FIXTURES / 'Kernels.lean.txt').read_text()
KERNEL = 'nvshmem_device_producer_all_gather_2d_put_block_kernel'
# The launch types reviewed on #848, written out rather than read back from the Lean file.
SIGNATURE = {
    'pointers': [['remote_tensor_ptr', 'fp16'], ['signal_buffer_ptr', 'i64']],
    'scalars': [['elem_per_rank', 'integer'], ['size_per_elem', 'integer'], ['signal_target', 'integer'],
                ['local_rank', 'integer'], ['world_size', 'integer']],
    'constexpr': ['DISPATCH_BLOCK_NUM'],
}


def check(python, lean=LEAN):
    return jit_correspondence.check(python, lean, KERNEL, KERNEL, 'signature', SIGNATURE)


def mutate(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new)


class TritonDistJitTests(unittest.TestCase):
    def test_both_tutorial_files_pass_with_the_reviewed_signature(self):
        for name in SOURCES:
            with self.subTest(name=name):
                python = (FIXTURES / name).read_text()
                self.assertIn('@triton_dist.jit\ndef ' + KERNEL, python)
                result = check(python)
                self.assertEqual((result['status'], result['mode'], result['statements']),
                                 ('PASS', 'pasted_body', 2))

    def test_inventory_finds_the_kernel(self):
        for name in SOURCES:
            with self.subTest(name=name):
                self.assertEqual([f['function'] for f in jit_functions(FIXTURES / name)], [KERNEL])

    def test_body_mutant_is_rejected(self):
        lean = mutate(LEAN, 'libshmem_device.NVSHMEM_SIGNAL_SET', 'libshmem_device.NVSHMEM_SIGNAL_ADD')
        for name in SOURCES:
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, 'statement correspondence mismatch'):
                check((FIXTURES / name).read_text(), lean)

    def test_signature_mutant_is_rejected(self):
        lean = mutate(LEAN, '("signal_buffer_ptr", .i64)', '("signal_buffer_ptr", .i32)')
        for name in SOURCES:
            with self.subTest(name=name), self.assertRaisesRegex(
                    ValueError, 'call signature differs from the reviewed launch types'):
                check((FIXTURES / name).read_text(), lean)

    def test_unrelated_decorator_is_rejected(self):
        python = mutate((FIXTURES / SOURCES[0]).read_text(), '@triton_dist.jit\n', '@torch.compile\n')
        with self.assertRaisesRegex(ValueError, 'expected one explicitly selected @triton.jit function'):
            check(python)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'kernel.py'
            path.write_text(python)
            self.assertEqual(jit_functions(path), [])


if __name__ == '__main__':
    unittest.main()
