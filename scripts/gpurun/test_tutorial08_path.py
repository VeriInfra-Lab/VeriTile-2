#!/usr/bin/env python3
"""Self-test of the `t08-path-001` request: the batch and the harness's wrappers. No GPU, torch or triton_dist needed."""
import contextlib
from hashlib import sha256
import importlib.util
import io
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(SCRIPTS.parent))
from experiments.interp_gpu.internode_logical import harness as internode
from experiments.interp_gpu.smoke import tutorial08_path as t08
from gpurun import run

BATCH = SCRIPTS.parent / 'experiments/interp_gpu/batches/t08-path-001'

# The dispatch of RS:793-810, with the failure the pinned ring path has on None (RS:281, RS:538-543).
LIBRARY = '''
ANSWER = None
def has_fullmesh_nvlink():
    return ANSWER
def reduce_scatter_for_each_node(input, ctx, output):
    return 'full-mesh'
def reduce_scatter_for_each_node_ring(input, ctx, output):
    return output.data_ptr()
def reduce_scatter_multi_node(input, ctx, output=None):
    out_each_node = output if ctx.nnodes == 1 else None
    if not has_fullmesh_nvlink():
        return reduce_scatter_for_each_node_ring(input, ctx, out_each_node)
    return reduce_scatter_for_each_node(input, ctx, out_each_node)
'''

# What the tutorial's __main__ does with the library: M = 16384 (T08:474), the context's assertion (RS:157), then
# three reduce-scatter calls instead of 120.
TUTORIAL = '''
import os
from types import SimpleNamespace
import triton_dist.kernels.nvidia.reduce_scatter as rs
if __name__ == '__main__':
    world, local = int(os.environ['WORLD_SIZE']), int(os.environ['LOCAL_WORLD_SIZE'])
    print('heap seen by the runtime start:', os.environ.get('NVSHMEM_SYMMETRIC_SIZE', '<unset>'))
    assert 16384 % world == 0
    ctx = SimpleNamespace(nnodes=world // local, local_world_size=local, world_size=world)
    for _ in range(3):
        rs.reduce_scatter_multi_node(None, ctx, SimpleNamespace(data_ptr=lambda: 0))
'''


class Batch(unittest.TestCase):
    def test_one_node_and_two_logical_nodes_on_four_gpus_with_heap_reruns(self):
        batch = run.load_batch(BATCH)
        self.assertEqual(batch['requires'], {'sm': 90, 'gpus': 4, 'nodes': 1, 'env': 'triton-dist'})
        shape = {t['id']: (t['launcher'], t['ranks'], t.get('logical_nodes'), t['launch'], t['repeats'])
                 for t in batch['tests']}
        heap = {'nvshmem_symmetric_size': 2000000000}
        self.assertEqual(shape, {
            'one_node/tutorial': ('triton-dist', 4, None, {}, 1),
            'logical_nodes/tutorial': ('triton-dist-logical-nodes', 4, 2, {}, 1),
            'logical_nodes/forced_ring': ('triton-dist-logical-nodes', 4, 2, {'force_ring': True}, 1),
            'one_node/tutorial_heap_2e9': ('triton-dist', 4, None, heap, 1),
            'logical_nodes/tutorial_heap_2e9': ('triton-dist-logical-nodes', 4, 2, heap, 1),
            'logical_nodes/forced_ring_heap_2e9': ('triton-dist-logical-nodes', 4, 2, {'force_ring': True, **heap}, 1)})
        for test in batch['tests']:
            self.assertEqual(test['entry'], 'experiments/interp_gpu/smoke/tutorial08_path.py::run')
            self.assertEqual(test['outputs'], [{'name': 'path', 'dtype': 'int32', 'shape': [10],
                                                'sentinel': '0x80000000'}])


class Harness(unittest.TestCase):
    def call(self, rank, world, local, answer, launch):
        """Run the harness on stand-ins of the library and the tutorial; return (torch.tensor's values or the
        exception type the tutorial raised, stdout)."""
        with tempfile.TemporaryDirectory() as temp:
            library, tutorial = Path(temp) / 'reduce_scatter.py', Path(temp) / t08.TUTORIAL
            library.write_text(LIBRARY)
            tutorial.write_text(TUTORIAL)
            spec = importlib.util.spec_from_file_location('triton_dist.kernels.nvidia.reduce_scatter', library)
            rs = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(rs)
            rs.ANSWER = answer
            nv_utils = types.SimpleNamespace(with_pynvml=lambda: answer, has_fullmesh_nvlink=rs.has_fullmesh_nvlink)
            packages = {name: types.ModuleType(name) for name in
                        ('triton_dist', 'triton_dist.kernels', 'triton_dist.kernels.nvidia')}
            packages['triton_dist'].nv_utils = nv_utils
            packages['triton_dist'].kernels = packages['triton_dist.kernels']
            packages['triton_dist.kernels'].nvidia = packages['triton_dist.kernels.nvidia']
            packages['triton_dist.kernels.nvidia'].reduce_scatter = rs
            torch = mock.MagicMock()
            out = io.StringIO()
            with mock.patch.dict(sys.modules, {**packages, 'torch': torch, 'triton_dist.nv_utils': nv_utils,
                                               'triton_dist.kernels.nvidia.reduce_scatter': rs}), \
                 mock.patch.dict(os.environ, RANK=str(rank), WORLD_SIZE=str(world), LOCAL_WORLD_SIZE=str(local)), \
                 mock.patch.object(internode, 'tutorial_file', lambda name: Path(temp) / name), \
                 mock.patch.object(t08, 'TUTORIAL_SHA256', sha256(tutorial.read_bytes()).hexdigest()), \
                 mock.patch.object(t08, 'RS_SHA256', sha256(library.read_bytes()).hexdigest()), \
                 mock.patch.object(t08, 'listed_gpus', return_value=6), contextlib.redirect_stdout(out):
                os.environ.pop('NVSHMEM_SYMMETRIC_SIZE', None)  # launch.sh sets it later in a real rank
                try:
                    t08.run(rank, world, {}, {'path': mock.MagicMock()}, launch)
                except (AssertionError, AttributeError) as error:
                    return type(error), out.getvalue()
            (values,), _ = torch.tensor.call_args
            return values, out.getvalue()

    def test_heap_rerun_sets_the_size_before_the_runtime_starts(self):
        values, log = self.call(3, 4, 4, False, {'nvshmem_symmetric_size': 2000000000})
        self.assertEqual(values, [3, 4, 4, 1, 0, 0, 0, 0, 3, 6])
        self.assertIn('NVSHMEM_SYMMETRIC_SIZE=2000000000', log)
        self.assertIn('heap seen by the runtime start: 2000000000', log)

    def test_default_heap_is_left_to_the_launcher(self):
        _, log = self.call(3, 4, 4, False, {})
        self.assertIn('NVSHMEM_SYMMETRIC_SIZE=<unset>', log)

    def test_six_ranks_stop_at_the_context_assertion_after_printing_the_library_answer(self):
        result, log = self.call(5, 6, 6, False, {})
        self.assertIs(result, AssertionError)
        self.assertIn('t08-path rank 5: RANK=5 WORLD_SIZE=6 LOCAL_WORLD_SIZE=6 with_pynvml()=False', log)
        self.assertIn('t08-path rank 5: library has_fullmesh_nvlink()=False', log)
        self.assertNotIn('enters', log)

    def test_four_ranks_on_one_node_take_the_ring_path(self):
        values, log = self.call(3, 4, 4, False, {})
        self.assertEqual(values, [3, 4, 4, 1, 0, 0, 0, 0, 3, 6])
        self.assertIn('enters reduce_scatter_for_each_node_ring (ring): nnodes=1 local_world_size=4', log)

    def test_two_logical_nodes_with_full_mesh(self):
        values, log = self.call(2, 4, 2, True, {})
        self.assertEqual(values, [2, 4, 2, 2, 1, 1, 0, 3, 0, 6])
        self.assertIn('enters reduce_scatter_for_each_node (full-mesh copies): nnodes=2', log)

    def test_forced_ring_on_two_nodes_reaches_the_host_failure(self):
        result, log = self.call(0, 4, 2, True, {'force_ring': True})
        self.assertIs(result, AttributeError)
        self.assertIn('library has_fullmesh_nvlink()=True', log)
        self.assertIn('RS:807 asks has_fullmesh_nvlink(): library True, the harness returns False', log)
        self.assertIn('enters reduce_scatter_for_each_node_ring (ring): nnodes=2', log)
        self.assertNotIn('tutorial returned', log)

    def test_other_tutorial_source_is_refused_before_it_runs(self):
        with tempfile.TemporaryDirectory() as temp:
            wrong = Path(temp) / t08.TUTORIAL
            wrong.write_text('raise Exception("must not be evaluated")')
            with self.assertRaisesRegex(ValueError, 'differs'):
                t08.checked(wrong, t08.TUTORIAL_SHA256, 'tutorial 08')


if __name__ == '__main__':
    unittest.main()
