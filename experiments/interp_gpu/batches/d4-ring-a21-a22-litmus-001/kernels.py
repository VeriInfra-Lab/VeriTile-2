"""Triton-distributed GPU litmus kernels for D4 ring A21 and A22 (Issue #1590).

These kernels isolate and combine the two sides of the cross-rank handoff in
`bench/dist/moe/moe_reduce_rs/moe_reduce_rs_fixed.py`:

- Writer side (A21 `d4_ring_signal_fence_cumulative`, `moe_reduce_rs_fixed.py:724-731`
  and `moe_utils.py:438`): `K` producer CTAs write disjoint P2P slices of a
  symmetric payload buffer via `dl.symm_at` + `tl.store`, run `__syncthreads()`,
  and increment a local non-symmetric counter with `atomic_add(..., scope="sys",
  semantic="acq_rel")` (or `"release"` in the negative control matching pinned
  original `moe_reduce_rs.py:724-730`). Only the last arriver (`value == npid - 1`)
  executes `libshmem_device.fence()` (omitted in the negative control) and then
  `libshmem_device.signal_op(..., NVSHMEM_SIGNAL_SET, peer)`.
- Reader side (A22 `d4_ring_signal_wait_acquire`, `moe_reduce_rs_fixed.py:688-691`
  and `moe_utils.py:435`): thread 0 of each reader CTA runs
  `libshmem_device.signal_wait_until(..., NVSHMEM_CMP_EQ, 1)` followed by
  `__syncthreads()` (with no post-wait fence in the A22 test, or an explicit
  `__fence("acq_rel", "sys")` in the strong-reader control), and all threads of
  the CTA then load the symmetric payload via `tl.load`.

Each trial uses a distinct pre-initialized slot (`trial = 0 .. N_TRIALS - 1`)
with an explicit pre-trial reader L1 cache-warming handshake (`symm_ready_ptr`)
so there is no cross-trial buffer reuse and no race between warmup and writes.
"""
import triton.language as tl
import triton_dist
import triton_dist.language as dl
from triton_dist.language.extra import libshmem_device
from triton_dist.language.extra.cuda.language_extra import __fence
from triton_dist.language.extra.language_extra import __syncthreads, atomic_add, tid


@triton_dist.jit
def d4_litmus_writer_kernel(
    symm_payload_ptr,
    symm_signal_ptr,
    symm_ready_ptr,
    counter_ptr,
    peer,
    round_tag,
    N_TRIALS: tl.constexpr,
    TOTAL_CELLS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    WRITER_COUNTER_ACQ_REL: tl.constexpr,
    WRITER_USE_FENCE: tl.constexpr,
    WRITER_EXTRA_SYS_FENCE: tl.constexpr,
):
    """Multi-CTA or single-CTA writer side mirroring D4 ring P2P store + notify."""
    pid = tl.program_id(axis=0)
    npid = tl.num_programs(axis=0)
    thread_idx = tid(0)
    peer_payload_ptr = dl.symm_at(symm_payload_ptr, peer)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    for trial in tl.range(0, N_TRIALS, step=1, loop_unroll_factor=1):
        # Synchronize with the reader's pre-trial L1 warmup phase for this fresh slot.
        if thread_idx == 0:
            libshmem_device.signal_wait_until(
                symm_ready_ptr + trial,
                libshmem_device.NVSHMEM_CMP_EQ,
                1,
            )
            __fence("acq_rel", "sys")
        __syncthreads()

        row_off = trial * TOTAL_CELLS
        expected_vals = (round_tag + row_off + offs).to(tl.int32)
        tl.store(peer_payload_ptr + row_off + offs, expected_vals)

        __syncthreads()
        if thread_idx == 0:
            if WRITER_COUNTER_ACQ_REL:
                value = atomic_add(counter_ptr + trial, 1, scope="sys", semantic="acq_rel")
            else:
                value = atomic_add(counter_ptr + trial, 1, scope="sys", semantic="release")
            if value == npid - 1:
                if WRITER_USE_FENCE:
                    libshmem_device.fence()
                if WRITER_EXTRA_SYS_FENCE:
                    __fence("acq_rel", "sys")
                libshmem_device.signal_op(
                    symm_signal_ptr + trial,
                    1,
                    libshmem_device.NVSHMEM_SIGNAL_SET,
                    peer,
                )
        __syncthreads()


@triton_dist.jit
def d4_litmus_reader_kernel(
    symm_payload_ptr,
    symm_signal_ptr,
    symm_ready_ptr,
    reader_counter_ptr,
    warmup_sink_ptr,
    captured_ptr,
    peer,
    N_TRIALS: tl.constexpr,
    TOTAL_CELLS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    N_TILES: tl.constexpr,
    READER_POST_WAIT_FENCE: tl.constexpr,
):
    """Reader side mirroring D4 ring signal_wait_until + __syncthreads() + payload load."""
    pid = tl.program_id(axis=0)
    npid = tl.num_programs(axis=0)
    thread_idx = tid(0)

    for trial in tl.range(0, N_TRIALS, step=1, loop_unroll_factor=1):
        row_off = trial * TOTAL_CELLS

        # Phase 1: pre-warm this CTA's L1 cache with the pre-trial initial value.
        for tile_idx in range(pid, N_TILES, npid):
            rot_tile = (tile_idx + trial) % N_TILES
            offs = rot_tile * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            warm_vals = tl.load(symm_payload_ptr + row_off + offs)
            tl.store(warmup_sink_ptr + row_off + offs, warm_vals)

        __syncthreads()
        if thread_idx == 0:
            rval = atomic_add(reader_counter_ptr + trial, 1, scope="sys", semantic="acq_rel")
            if rval == npid - 1:
                libshmem_device.fence()
                __fence("acq_rel", "sys")
                libshmem_device.signal_op(
                    symm_ready_ptr + trial,
                    1,
                    libshmem_device.NVSHMEM_SIGNAL_SET,
                    peer,
                )
        __syncthreads()

        # Phase 2: wait for writer signal (matching moe_reduce_rs_fixed.py:688-691).
        if thread_idx == 0:
            libshmem_device.signal_wait_until(
                symm_signal_ptr + trial,
                libshmem_device.NVSHMEM_CMP_EQ,
                1,
            )
            if READER_POST_WAIT_FENCE:
                __fence("acq_rel", "sys")
        __syncthreads()

        # Phase 3: load P2P payload immediately after wait + barrier (cf. moe_utils.py:435).
        for tile_idx in range(pid, N_TILES, npid):
            rot_tile = (tile_idx + trial) % N_TILES
            offs = rot_tile * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            obs_vals = tl.load(symm_payload_ptr + row_off + offs)
            tl.store(captured_ptr + row_off + offs, obs_vals)
