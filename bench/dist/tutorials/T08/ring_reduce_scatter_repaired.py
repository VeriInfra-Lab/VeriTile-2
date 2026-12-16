# Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/reduce_scatter.py:182-191,247-285
# Licence: MIT
# Changes: patched against the pinned source; replace the host-driven ring (reduce_scatter.py:247-285) with a new single-CTA fused device ring kernel (#1314 option (b)) whose K21 add loop is an inlined copy of add_continuous_kernel (reduce_scatter.py:182-191).
# New repaired device ring source for Tutorial 08 (#1300 / #1314 option (b)).
# NOT part of ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a.
# Standalone source: `reduce_scatter_ring_fused_op` is not wired into the tutorial
# host path (which still uses the pinned host ring), and this kernel has not been
# executed on a GPU.
#
# Replaces the pinned host-driven copy-engine + driver-SET/EQ ring in
# reduce_scatter.py:247-285 (`reduce_scatter_ring_push_1d_intra_node_ce`) with a
# single-CTA fused device ring kernel (`ring_reduce_scatter_fused_kernel`) using:
#   - `dl.wait(..., scope="gpu", semantic="acquire", waitValue=1)` + `dl.consume_token`
#     on each local K19 ready flag (`input_flag_ptr[segment]`),
#   - `libshmem_device.signal_wait_until(..., NVSHMEM_CMP_EQ, 1)` (NVSHMEM acquire)
#     on each incoming symmetric reduction flag (`symm_reduce_flag_ptr[segment]`),
#   - an inlined copy of the K21 elementwise BF16 add loop (`add_continuous_kernel`,
#     RS:182-191; no AST check compares this copy against `K21.addContinuous`),
#   - a CTA `__syncthreads()` between the stage-1/2 K21 store to `symm_reduce_ptr`
#     and the subsequent block-collective `putmem_signal_nbi_block`, and
#   - `libshmem_device.putmem_signal_nbi_block(..., NVSHMEM_SIGNAL_SET, to_rank)`
#     carrying payload + SHMEM-release signal to `to_rank = (rank - 1 + num_ranks) % num_ranks`.
#
# Concrete correspondence geometry in `K21RepairedRing.lean`:
#   - `num_ranks = 4` (single-node N = 4 primary target),
#   - `grid = (1,)` (`num_programs = 1`, matching `RingHandoffLaunch`'s single fused
#     CTA `ring r` per rank),
#   - `N = 2`, `BLOCK_SIZE = 2` (2 BF16 elements = 4 bytes per segment, matching
#     `K21.k21_run_two` and `RingHandoffLaunch`'s 2-column geometry).
#   - Single call starting from cleared flags (owner Q6 (a); repeated calls are #1274).

from typing import Optional

import torch
import triton
import triton.language as tl
import triton_dist
import triton_dist.language as dl
from triton_dist.language.extra import libshmem_device
from triton_dist.language.extra.cuda.language_extra import __syncthreads


@triton_dist.jit
def ring_reduce_scatter_fused_kernel(
    rank,
    num_ranks,
    input_ptr,
    input_flag_ptr,
    symm_reduce_ptr,
    symm_reduce_flag_ptr,
    output_ptr,
    N,
    BLOCK_SIZE: tl.constexpr,
):
    to_rank = (rank - 1 + num_ranks) % num_ranks
    pid = tl.program_id(axis=0)
    n_blocks = tl.cdiv(N, BLOCK_SIZE)
    num_pid = tl.num_programs(axis=0)
    for stage in range(num_ranks):
        segment = (rank + stage + 1) % num_ranks
        seg_off = segment * N
        in_seg_ptr = input_ptr + seg_off
        red_seg_ptr = symm_reduce_ptr + seg_off
        token = dl.wait(input_flag_ptr + segment, 1, scope="gpu", semantic="acquire", waitValue=1)
        in_seg_ptr = dl.consume_token(in_seg_ptr, token)
        if stage == 0:
            libshmem_device.putmem_signal_nbi_block(
                red_seg_ptr,
                in_seg_ptr,
                N * 2,
                symm_reduce_flag_ptr + segment,
                1,
                libshmem_device.NVSHMEM_SIGNAL_SET,
                to_rank,
            )
        else:
            libshmem_device.signal_wait_until(
                symm_reduce_flag_ptr + segment,
                libshmem_device.NVSHMEM_CMP_EQ,
                1,
            )
            if stage == num_ranks - 1:
                for n in range(pid, n_blocks, num_pid):
                    offs = n * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
                    mask = offs < N
                    lhs = tl.load(in_seg_ptr + offs, mask)
                    rhs = tl.load(red_seg_ptr + offs, mask)
                    tl.store(output_ptr + offs, lhs + rhs, mask)
            else:
                for n in range(pid, n_blocks, num_pid):
                    offs = n * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
                    mask = offs < N
                    lhs = tl.load(in_seg_ptr + offs, mask)
                    rhs = tl.load(red_seg_ptr + offs, mask)
                    tl.store(red_seg_ptr + offs, lhs + rhs, mask)
                __syncthreads()
                libshmem_device.putmem_signal_nbi_block(
                    red_seg_ptr,
                    red_seg_ptr,
                    N * 2,
                    symm_reduce_flag_ptr + segment,
                    1,
                    libshmem_device.NVSHMEM_SIGNAL_SET,
                    to_rank,
                )


def reduce_scatter_ring_fused_op(
    rank: int,
    num_ranks: int,
    input_tensor: torch.Tensor,
    input_flag: torch.Tensor,
    symm_reduce_tensor: torch.Tensor,
    symm_reduce_flag: torch.Tensor,
    output: Optional[torch.Tensor] = None,
    rs_stream: Optional[torch.cuda.Stream] = None,
    block_size: int = 2,
) -> torch.Tensor:
    """Launch the single-CTA repaired device ring kernel on `rs_stream` after GEMM.

    Launches with `grid = (1,)` (`num_programs = 1`) to match `RingHandoffLaunch`'s
    single fused ring CTA `ring r` per rank. Caller must ensure single-call cleared
    flags (`input_flag == 0`, `symm_reduce_flag == 0`) prior to the GEMM producer.
    """
    assert input_tensor.dtype == torch.bfloat16 and input_tensor.is_contiguous()
    assert symm_reduce_tensor.dtype == torch.bfloat16 and symm_reduce_tensor.is_contiguous()
    assert input_tensor.numel() % num_ranks == 0
    elems_per_rank = input_tensor.numel() // num_ranks
    if output is None:
        m_per_rank = input_tensor.shape[0] // num_ranks
        output = torch.empty(
            (m_per_rank, *input_tensor.shape[1:]),
            dtype=input_tensor.dtype,
            device=input_tensor.device,
        )
    stream = rs_stream if rs_stream is not None else torch.cuda.current_stream()
    with torch.cuda.stream(stream):
        ring_reduce_scatter_fused_kernel[(1,)](
            rank,
            num_ranks,
            input_tensor,
            input_flag,
            symm_reduce_tensor,
            symm_reduce_flag,
            output,
            elems_per_rank,
            BLOCK_SIZE=block_size,
        )
    return output
