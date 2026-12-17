"""V3.7 on two local ranks with the checked, repaired T07 producer and consumer.

The sequential side waits for both ready words on its consumer stream before
launching K17. K17 retains its per-tile guards on both sides. The redundant
checks are a harness-level difference from SeqLaunch.lean's pure GEMM phase.
"""
from contextlib import nullcontext
from hashlib import sha256
import importlib
import importlib.util
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
TUTORIAL = ROOT / 'bench/dist/tutorials/T07/07-overlapping-allgather-gemm-fixed.py'
DIGEST = 'b65dedaed6d147c6b2a2cc9f7f4512e59feebd652a937872155ea211512e73bf'


def _tutorial():
    if sha256(TUTORIAL.read_bytes()).hexdigest() != DIGEST:
        raise ValueError('recheck the V3.7 T07 binding')
    spec = importlib.util.spec_from_file_location('v3_t07_fixed', TUTORIAL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _validate(torch, rank, ranks, inputs, outputs, launch):
    if (ranks != 2 or rank not in (0, 1) or int(os.environ['LOCAL_WORLD_SIZE']) != ranks
            or int(os.environ['LOCAL_RANK']) != rank):
        raise ValueError('V3.7 needs two ranks on one node')
    rows = launch['rows']
    if rows not in (128, 129) or launch != {
            'rows': rows, 'N_per_rank': 128, 'K': 64, 'BLOCK_M': 128, 'BLOCK_N': 128, 'BLOCK_K': 64,
            'group_size_m': 8, 'num_warps': 8, 'num_stages': 3, 'ready_value': 1, 'NUM_SMS': 2, 'grid': [2]}:
        raise ValueError('unexpected V3.7 launch')
    for t, shape in ((inputs['A'], (2, rows, 64)), (inputs['B'], (2, 128, 64)),
                     (outputs['original'], (2 * rows, 128)), (outputs['candidate'], (2 * rows, 128))):
        if (tuple(t.shape) != shape or t.dtype != torch.float16 or t.device != inputs['A'].device
                or not t.is_contiguous()):
            raise ValueError('V3.7 requires matching contiguous FP16 tensors')


def run(rank, ranks, inputs, outputs, launch, *, timer=None):
    import torch
    import triton
    td_utils = importlib.import_module('triton_dist.utils')
    finalize_distributed = td_utils.finalize_distributed
    initialize_distributed = td_utils.initialize_distributed
    nvshmem_barrier_all_on_stream = td_utils.nvshmem_barrier_all_on_stream
    nvshmem_create_tensor = td_utils.nvshmem_create_tensor
    nvshmem_free_tensor_sync = td_utils.nvshmem_free_tensor_sync

    _validate(torch, rank, ranks, inputs, outputs, launch)
    t07 = _tutorial()
    rows, n, k = launch['rows'], launch['N_per_rank'], launch['K']
    m, value = ranks * rows, launch['ready_value']
    a, b = inputs['A'][rank], inputs['B'][rank]
    group = initialize_distributed()
    try:
        if (group.rank(), group.size()) != (rank, ranks):
            raise ValueError('T07 runtime rank/world disagrees with launcher')
        current, producer = torch.cuda.current_stream(), torch.cuda.Stream()
        # The unused comm_buf_ptr is a formal argument of K17. TMA descriptor
        # allocations follow the allocator hook of ag_gemm_persistent_op.
        comm = torch.empty((1,), device=a.device, dtype=torch.int8)
        triton.set_allocator(lambda size, alignment, stream: torch.empty(size, device=a.device, dtype=torch.int8))
        gathered = nvshmem_create_tensor((m, k), torch.float16)
        try:
            ready = nvshmem_create_tensor((ranks,), torch.int64)
            try:
                for side in timer if timer is not None else ('original', 'candidate'):
                    gathered.zero_()
                    ready.zero_()
                    gathered[rank * rows:(rank + 1) * rows].copy_(a)
                    nvshmem_barrier_all_on_stream(current)
                    with timer.measure(side) if timer is not None else nullcontext():
                        t07.publish_ready[(1,)](ready[rank:], value, rank)
                        producer.wait_stream(current)
                        with torch.cuda.stream(producer):
                            t07.put_segment_signal[(1,)](gathered, ready, rank, rows * k,
                                                         a.element_size(), value, 1 - rank)
                        if side == 'original':
                            for peer in range(ranks):
                                t07.await_forward[(1,)](ready[peer:], value)
                        t07.kernel_consumer_gemm_persistent[tuple(launch['grid'])](
                            gathered, b, outputs[side], m, n, k, rank, ranks, ready, comm,
                            launch['BLOCK_M'], launch['BLOCK_N'], launch['BLOCK_K'], launch['group_size_m'],
                            False, NUM_SMS=launch['NUM_SMS'], ready_value=value, local_world_size=ranks,
                            num_stages=launch['num_stages'], num_warps=launch['num_warps'])
                        current.wait_stream(producer)
                    nvshmem_barrier_all_on_stream(current)
                    torch.cuda.synchronize()
            finally:
                nvshmem_free_tensor_sync(ready)
        finally:
            nvshmem_free_tensor_sync(gathered)
    finally:
        finalize_distributed()
