"""Project-written (项目自写) Triton-distributed kernel for K24 `cached_notify_dispatch`.

This kernel was written for this project. It is not an upstream Triton-distributed kernel:
the pinned Triton-distributed tree (`7908e4ea`) has no counterpart for DeepEP's cached
dispatch notification (#2674). Owner list 79 item 3c asks for a project-written source and
a GPU batch; the proof waits for the #2597 approach.

It implements the algorithm of the TileScale reference `cached_notify_dispatch_main`
(`bench/tilelang/deepep_v1/intranode/dispatch.py`, `DD:192`, DeepEP v1 intranode): one
program meets every rank at a barrier, clears the four symmetric channel buffers
(`channel_start_offset`, `channel_end_offset`, `channel_head_idx`, `channel_tail_idx`, each
`[C, R]` int32) and meets every rank again, so that a later dispatch reuses the layout and
prefix matrices of an earlier notification.

Difference from the reference, which does not change the outputs: the barrier is NVSHMEM
`barrier_all_block`; the reference uses `T.sync_blocks` and `T.barrier_blocks`.
"""
import triton
import triton.language as tl
import triton_dist
from triton_dist.language.extra import libshmem_device


@triton_dist.jit
def cached_notify_dispatch_kernel(
    channel_start_offset_ptr,
    channel_end_offset_ptr,
    channel_head_idx_ptr,
    channel_tail_idx_ptr,
    NUM_CELLS: tl.constexpr,
    CELLS_PAD: tl.constexpr,
):
    libshmem_device.barrier_all_block()
    offs = tl.arange(0, CELLS_PAD)
    mask = offs < NUM_CELLS
    zeros = tl.zeros([CELLS_PAD], dtype=tl.int32)
    tl.store(channel_start_offset_ptr + offs, zeros, mask=mask)
    tl.store(channel_end_offset_ptr + offs, zeros, mask=mask)
    tl.store(channel_head_idx_ptr + offs, zeros, mask=mask)
    tl.store(channel_tail_idx_ptr + offs, zeros, mask=mask)
    libshmem_device.barrier_all_block()


def cached_notify_dispatch(num_ranks, num_channels,
                           channel_start_offset, channel_end_offset, channel_head_idx, channel_tail_idx):
    """Clear the four `[C, R]` int32 NVSHMEM symmetric channel buffers between two barriers."""
    cells = num_channels * num_ranks
    cached_notify_dispatch_kernel[(1, )](
        channel_start_offset, channel_end_offset, channel_head_idx, channel_tail_idx,
        NUM_CELLS=cells, CELLS_PAD=triton.next_power_of_2(cells), num_warps=4,
    )
