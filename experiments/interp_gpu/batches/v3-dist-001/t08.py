"""V3.8, four local ranks. Bind the repaired T08 ring explicitly.

The Lean equivalence starts at precomputed GEMM tiles. Replication, the
physical producer, BF16 rounding and the runtime are outside that theorem.
"""
from contextlib import ExitStack, nullcontext
from hashlib import sha256
import importlib
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
T08 = HERE.parents[3] / 'bench/dist/tutorials/T08'


def _components():
    # Import the pinned tutorial by filename, including its sibling import.
    for name, digest in (
            ('08-overlapping-gemm-reduce-scatter-fixed.py',
             'd67ddde98c21d3583e2bde0f6898fbfd06a01750c19b2e561ad961e9f3dc9663'),
            ('reduce_scatter_mesh_fixed.py',
             '35217a592afccdb310ce0e9b0e51feaf124bb61e62b40fc15c250d2cf3903378')):
        if sha256((T08 / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f'recheck the V3.8 binding of {name}')
    sys.path[:0] = [str(T08), str(HERE)]
    try:
        producer = importlib.import_module('08-overlapping-gemm-reduce-scatter-fixed')
        mesh = importlib.import_module('reduce_scatter_mesh_fixed')
        transport = importlib.import_module('t08_transport')
        return producer, mesh, transport
    finally:
        del sys.path[:2]


def _ring(rank, sequential, gemm, ready, buf, flags, out, mesh, transport):
    segments = [(rank + step + 1) % 4 for step in range(4)]
    if sequential:
        for s in segments:
            mesh.wait_for_gemm_shard[(1,)](ready[s], num_warps=1)
    for step, s in enumerate(segments):
        rows = slice(s * 128, (s + 1) * 128)
        local, partial = gemm[rows], buf[rows]
        if not sequential:
            mesh.wait_for_gemm_shard[(1,)](ready[s], num_warps=1)
        if step:
            transport.receive[(1,)](flags[s], num_warps=1)
            mesh.add_continuous(local, partial, out if step == 3 else partial)
        if step != 3:
            transport.push[(1,)](partial, partial if step else local,
                                  partial.numel() * partial.element_size(),
                                  flags[s], (rank + 3) % 4, num_warps=4)


def run(rank, ranks, inputs, outputs, launch, *, timer=None):
    expected = dict(logical_rows_per_rank=1, logical_columns=2, physical_M=512, physical_N=512,
                    BLOCK_M=128, BLOCK_N=256, BLOCK_K=64, group_size_m=8, num_warps=8,
                    num_stages=3, NUM_SMS=8, grid=[8], path='one-node ring')
    k = launch.get('K')
    if (ranks != 4 or rank not in range(4) or int(os.environ['LOCAL_WORLD_SIZE']) != 4
            or int(os.environ['LOCAL_RANK']) != rank or k not in (64, 72)
            or any(launch.get(key) != value for key, value in expected.items())):
        raise ValueError('V3.8 needs the declared four-rank, one-node T08 launch')
    import torch
    utils = importlib.import_module('triton_dist.utils')

    if (set(inputs) != {'A', 'B'} or inputs['A'].shape != (4, 4, k) or inputs['B'].shape != (4, k, 2)
            or set(outputs) != {'original', 'candidate'} or any(x.shape != (128, 512) for x in outputs.values())
            or any(x.dtype != torch.bfloat16 or not x.is_contiguous() or not x.is_cuda
                   for x in (*inputs.values(), *outputs.values()))):
        raise ValueError('V3.8 expects contiguous BF16 inputs and both local output tiles')
    producer, mesh, transport = _components()
    group = utils.initialize_distributed()
    try:
        if (group.rank(), group.size()) != (rank, ranks):
            raise ValueError('T08 runtime rank/world disagrees with launcher')
        a = inputs['A'][rank].repeat_interleave(128, dim=0).contiguous()
        b = inputs['B'][rank].T.repeat_interleave(256, dim=0).contiguous()
        current = torch.cuda.current_stream()
        consumer = torch.cuda.Stream(priority=-1)
        for side in timer if timer is not None else ('original', 'candidate'):
            # Fresh symmetric memory and cleared flags on every side. The
            # runner provides separate sentinel-filled outputs for each side.
            with ExitStack() as resources:
                def fresh(shape, dtype):
                    tensor = utils.nvshmem_create_tensor(shape, dtype)
                    resources.callback(utils.nvshmem_free_tensor_sync, tensor)
                    return tensor.zero_()

                gemm = fresh((512, 512), torch.bfloat16)
                buf = fresh((512, 512), torch.bfloat16)
                ready = fresh((4,), utils.NVSHMEM_SIGNAL_DTYPE)
                flags = fresh((4,), utils.NVSHMEM_SIGNAL_DTYPE)
                counters = torch.zeros((4,), device=a.device, dtype=torch.int32)
                utils.nvshmem_barrier_all_on_stream(current)
                consumer.wait_stream(current)
                with timer.measure(side) if timer is not None else nullcontext():
                    producer.gemm_rs_producer_persistent(a, b, gemm, ready, counters, 4, 4, 8,
                                                         BLOCK_SIZE_M=128, BLOCK_SIZE_N=256, BLOCK_SIZE_K=64,
                                                         GROUP_SIZE_M=8, STAGES=3)
                    with torch.cuda.stream(consumer):
                        _ring(rank, side == 'original', gemm, ready, buf, flags, outputs[side], mesh, transport)
                    current.wait_stream(consumer)
                utils.nvshmem_barrier_all_on_stream(current)
                current.synchronize()
    finally:
        utils.finalize_distributed()
