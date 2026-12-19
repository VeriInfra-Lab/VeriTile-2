"""Execute the original S8 b01/b02 Python files on two ranks."""
from contextlib import ExitStack
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
KERNELS = {'LIT-b01': 'notify_wait_system', 'LIT-b02': 'notify_wait_device_scope_two_ranks'}


def run(rank, ranks, inputs, outputs, launch):
    case = launch['case']
    if ranks != 2 or rank not in (0, 1) or case not in KERNELS or inputs:
        raise ValueError('expected b01 or b02 on exactly two ranks with no inputs')

    import torch
    from triton_dist import utils
    from gpurun.run import load_entry

    name = KERNELS[case]
    kernel = load_entry(f'tests/dist_litmus/{case[4:]}_{name}.py::{name}', ROOT)
    with ExitStack() as stack:
        group = utils.initialize_distributed()
        stack.callback(utils.finalize_distributed)
        if (group.rank(), group.size()) != (rank, ranks):
            raise ValueError('rank mismatch')
        queue = utils.nvshmem_create_tensor((1,), torch.int32)
        stack.callback(utils.nvshmem_free_tensor_sync, queue)
        signal = utils.nvshmem_create_tensor((1,), utils.NVSHMEM_SIGNAL_DTYPE)
        stack.callback(utils.nvshmem_free_tensor_sync, signal)
        queue.fill_(0)
        signal.fill_(0)
        stream = torch.cuda.current_stream()
        utils.nvshmem_barrier_all_on_stream(stream)
        kernel[(1,)](queue, signal, outputs['out'], num_warps=1)
        utils.nvshmem_barrier_all_on_stream(stream)
        torch.cuda.synchronize()
