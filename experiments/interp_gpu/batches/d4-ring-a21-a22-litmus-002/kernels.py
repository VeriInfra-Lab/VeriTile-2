"""Triton-distributed GPU litmus kernels for D4 ring A21/A22 sensitivity batch (`d4-ring-a21-a22-litmus-002`).

Issue #2440 (`#974` follow-up to `d4-ring-a21-a22-litmus-001`, `#1998` / `#2053`):
increases H800 NVLink P2P message-passing reordering sensitivity while keeping
the exact D4 ring A21/A22 fenced pattern as the positive control under the
identical stress workload:

- Large multi-CTA (`32` writer CTAs, `32` reader CTAs), multi-segment (`16`
  segments/CTA x `128` int32 cells = `256 KiB` = `2,048` 128-byte cache lines
  per trial) payload laid out across a `64 MiB` symmetric buffer
  `(N_SEGMENTS, N_TRIALS, WRITER_CTAS, BLOCK_SIZE)`.
- Bijective strided-window and strided-CTA addressing (`WINDOW_STRIDE`,
  `CTA_STRIDE`, `SEG_ORDER_STRIDE`, each coprime to its dimension) so
  consecutive segment stores jump across distant 4 MiB HBM/L2 partitions with
  zero cross-trial buffer reuse and zero software data races under Sequential
  Consistency (SC).
- Race-free reader L1 cache-warming handshake (`symm_ready_ptr`) before each
  trial; each reader CTA warms its own `8 KiB` slice (fitting completely inside
  one Hopper SM L1 cache) and then verifies all `N_SEGMENTS` segments in reverse
  segment order (`N_SEGMENTS - 1` down to `0`) immediately after waking from the
  writer signal.

Five explicit `@triton_dist.jit` kernels (no compile-time branch ambiguity):

1. `d4_ring_fenced_positive_writer_kernel`:
   Positive control writer matching `moe_reduce_rs_fixed.py:724-731` (A21):
   `__syncthreads()`, `atomic_add(..., scope="sys", semantic="acq_rel")`,
   last arriver executes `libshmem_device.fence()` followed by
   `libshmem_device.signal_op(..., NVSHMEM_SIGNAL_SET, peer)`.
2. `d4_ring_unfenced_negative_writer_kernel`:
   Negative control 1 writer matching pinned original `moe_reduce_rs.py:724-730`:
   `__syncthreads()`, `atomic_add(..., scope="sys", semantic="release")`,
   last arriver executes `libshmem_device.signal_op(..., NVSHMEM_SIGNAL_SET, peer)`
   with NO `libshmem_device.fence()` and NO post-store fence.
3. `d4_ring_relaxed_signal_negative_writer_kernel`:
   Negative control 2/3 writer removing all writer-side release/fence ordering:
   `__syncthreads()`, `atomic_add(..., scope="gpu", semantic="relaxed")`,
   last arriver signals the peer with a relaxed P2P store
   `st(peer_signal_ptr + trial, 1, scope="sys", semantic="relaxed")`
   (NO `libshmem_device.fence()`, NO `release`/`acq_rel`, NO `signal_op`).
4. `d4_ring_signal_wait_reader_kernel`:
   Reader matching `moe_reduce_rs_fixed.py:688-691` (A22):
   `libshmem_device.signal_wait_until(..., NVSHMEM_CMP_EQ, 1)` + `__syncthreads()`
   followed by reverse-order full payload verification.
5. `d4_ring_relaxed_poll_reader_kernel`:
   Negative control 3 reader replacing `signal_wait_until` with a relaxed
   system-scope spin load `while ld(..., scope="sys", semantic="relaxed") != 1:`
   + `__syncthreads()` followed by reverse-order full payload verification.

Every installed `triton_dist` module is loaded via `importlib.import_module`
and verified by exact raw-byte SHA-256 against Triton-distributed `7908e4ea`
before any attribute access.
"""
from hashlib import sha256
import importlib
from pathlib import Path
import types

TRITON_DIST_INIT_SHA256 = "96bb780572312b9d03de33d6489a884b5c088f10f4436429135db49d104628f2"
TRITON_DIST_LANG_SHA256 = "ecedee6d11b1d2f0c9732aadcd0181782b17dfe7425a20404e0298eef6a3c6c8"
TRITON_DIST_SHMEM_SHA256 = "ca86144f5d8f1cbc250b90babafbacfe03def4ee5af3c5171484841ea31cb3e3"
TRITON_DIST_LANG_EXTRA_SHA256 = "971541edc203810feb1c75f1963024520ab32e69fb35509814937eb829b83bc9"
TRITON_DIST_CUDA_EXTRA_SHA256 = "b7f4c8303ed6f04523e6f4de4c8367a74c8b79e7ee2342b3402b13716a77359b"


def verify_pinned_module(module, expected_sha256, label):
    """Verify an installed runtime module matches Triton-distributed 7908e4ea."""
    if not isinstance(module, types.ModuleType):
        raise TypeError(f"installed {label} is not a module (got {type(module).__name__})")
    mod_file = getattr(module, "__file__", None)
    if not mod_file:
        raise ValueError(f"installed {label} has no __file__ attribute")
    actual = sha256(Path(mod_file).read_bytes()).hexdigest()
    if actual != expected_sha256:
        raise ValueError(
            f"installed {label} differs from Triton-distributed 7908e4ea: "
            f"expected {expected_sha256}, got {actual}"
        )
    return actual


tl = importlib.import_module("triton.language")
triton_dist = importlib.import_module("triton_dist")
verify_pinned_module(triton_dist, TRITON_DIST_INIT_SHA256, "triton_dist/__init__.py")
dl = importlib.import_module("triton_dist.language")
verify_pinned_module(dl, TRITON_DIST_LANG_SHA256, "triton_dist/language/__init__.py")
libshmem_device = importlib.import_module("triton_dist.language.extra.libshmem_device")
verify_pinned_module(
    libshmem_device,
    TRITON_DIST_SHMEM_SHA256,
    "triton_dist/language/extra/libshmem_device.py",
)
_lang_extra = importlib.import_module("triton_dist.language.extra.language_extra")
verify_pinned_module(
    _lang_extra,
    TRITON_DIST_LANG_EXTRA_SHA256,
    "triton_dist/language/extra/language_extra.py",
)
_cuda_extra = importlib.import_module("triton_dist.language.extra.cuda.language_extra")
verify_pinned_module(
    _cuda_extra,
    TRITON_DIST_CUDA_EXTRA_SHA256,
    "triton_dist/language/extra/cuda/language_extra.py",
)

__fence = _cuda_extra.__fence
__syncthreads = _lang_extra.__syncthreads
atomic_add = _lang_extra.atomic_add
ld = _lang_extra.ld
st = _lang_extra.st
tid = _lang_extra.tid


@triton_dist.jit
def d4_ring_fenced_positive_writer_kernel(
    symm_payload_ptr,
    symm_signal_ptr,
    symm_ready_ptr,
    counter_ptr,
    peer,
    round_tag,
    N_TRIALS: tl.constexpr,
    N_SEGMENTS: tl.constexpr,
    WRITER_CTAS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    WINDOW_STRIDE: tl.constexpr,
    CTA_STRIDE: tl.constexpr,
    SEG_ORDER_STRIDE: tl.constexpr,
):
    """Positive control writer matching `moe_reduce_rs_fixed.py:724-731` (A21)."""
    pid = tl.program_id(axis=0)
    npid = tl.num_programs(axis=0)
    thread_idx = tid(0)
    peer_payload_ptr = dl.symm_at(symm_payload_ptr, peer)
    lanes = tl.arange(0, BLOCK_SIZE)

    for trial in tl.range(0, N_TRIALS, step=1, loop_unroll_factor=1):
        # Race-free handshake with reader's pre-trial L1 warmup phase.
        if thread_idx == 0:
            libshmem_device.signal_wait_until(
                symm_ready_ptr + trial,
                libshmem_device.NVSHMEM_CMP_EQ,
                1,
            )
            __fence("acq_rel", "sys")
        __syncthreads()

        for step in tl.range(0, N_SEGMENTS, step=1, loop_unroll_factor=1):
            seg = ((step + pid) * SEG_ORDER_STRIDE) % N_SEGMENTS
            slot_t = (trial + seg * WINDOW_STRIDE) % N_TRIALS
            cta_slot = (pid + seg * CTA_STRIDE + trial) % WRITER_CTAS
            flat_base = ((seg * N_TRIALS + slot_t) * WRITER_CTAS + cta_slot) * BLOCK_SIZE
            offs = flat_base + lanes
            expected_vals = (round_tag + offs).to(tl.int32)
            tl.store(peer_payload_ptr + offs, expected_vals)

        __syncthreads()
        if thread_idx == 0:
            value = atomic_add(counter_ptr + trial, 1, scope="sys", semantic="acq_rel")
            if value == npid - 1:
                libshmem_device.fence()
                libshmem_device.signal_op(
                    symm_signal_ptr + trial,
                    1,
                    libshmem_device.NVSHMEM_SIGNAL_SET,
                    peer,
                )
        __syncthreads()


@triton_dist.jit
def d4_ring_unfenced_negative_writer_kernel(
    symm_payload_ptr,
    symm_signal_ptr,
    symm_ready_ptr,
    counter_ptr,
    peer,
    round_tag,
    N_TRIALS: tl.constexpr,
    N_SEGMENTS: tl.constexpr,
    WRITER_CTAS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    WINDOW_STRIDE: tl.constexpr,
    CTA_STRIDE: tl.constexpr,
    SEG_ORDER_STRIDE: tl.constexpr,
):
    """Negative control 1 writer matching pinned original `moe_reduce_rs.py:724-730` (no fence)."""
    pid = tl.program_id(axis=0)
    npid = tl.num_programs(axis=0)
    thread_idx = tid(0)
    peer_payload_ptr = dl.symm_at(symm_payload_ptr, peer)
    lanes = tl.arange(0, BLOCK_SIZE)

    for trial in tl.range(0, N_TRIALS, step=1, loop_unroll_factor=1):
        # Race-free handshake with reader's pre-trial L1 warmup phase.
        if thread_idx == 0:
            libshmem_device.signal_wait_until(
                symm_ready_ptr + trial,
                libshmem_device.NVSHMEM_CMP_EQ,
                1,
            )
            __fence("acq_rel", "sys")
        __syncthreads()

        for step in tl.range(0, N_SEGMENTS, step=1, loop_unroll_factor=1):
            seg = ((step + pid) * SEG_ORDER_STRIDE) % N_SEGMENTS
            slot_t = (trial + seg * WINDOW_STRIDE) % N_TRIALS
            cta_slot = (pid + seg * CTA_STRIDE + trial) % WRITER_CTAS
            flat_base = ((seg * N_TRIALS + slot_t) * WRITER_CTAS + cta_slot) * BLOCK_SIZE
            offs = flat_base + lanes
            expected_vals = (round_tag + offs).to(tl.int32)
            tl.store(peer_payload_ptr + offs, expected_vals)

        __syncthreads()
        if thread_idx == 0:
            value = atomic_add(counter_ptr + trial, 1, scope="sys", semantic="release")
            if value == npid - 1:
                libshmem_device.signal_op(
                    symm_signal_ptr + trial,
                    1,
                    libshmem_device.NVSHMEM_SIGNAL_SET,
                    peer,
                )
        __syncthreads()


@triton_dist.jit
def d4_ring_relaxed_signal_negative_writer_kernel(
    symm_payload_ptr,
    symm_signal_ptr,
    symm_ready_ptr,
    counter_ptr,
    peer,
    round_tag,
    N_TRIALS: tl.constexpr,
    N_SEGMENTS: tl.constexpr,
    WRITER_CTAS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    WINDOW_STRIDE: tl.constexpr,
    CTA_STRIDE: tl.constexpr,
    SEG_ORDER_STRIDE: tl.constexpr,
):
    """Negative control 2/3 writer: relaxed GPU counter and relaxed P2P signal, no fence."""
    pid = tl.program_id(axis=0)
    npid = tl.num_programs(axis=0)
    thread_idx = tid(0)
    peer_payload_ptr = dl.symm_at(symm_payload_ptr, peer)
    peer_signal_ptr = dl.symm_at(symm_signal_ptr, peer)
    lanes = tl.arange(0, BLOCK_SIZE)

    for trial in tl.range(0, N_TRIALS, step=1, loop_unroll_factor=1):
        # Race-free handshake with reader's pre-trial L1 warmup phase.
        if thread_idx == 0:
            libshmem_device.signal_wait_until(
                symm_ready_ptr + trial,
                libshmem_device.NVSHMEM_CMP_EQ,
                1,
            )
            __fence("acq_rel", "sys")
        __syncthreads()

        for step in tl.range(0, N_SEGMENTS, step=1, loop_unroll_factor=1):
            seg = ((step + pid) * SEG_ORDER_STRIDE) % N_SEGMENTS
            slot_t = (trial + seg * WINDOW_STRIDE) % N_TRIALS
            cta_slot = (pid + seg * CTA_STRIDE + trial) % WRITER_CTAS
            flat_base = ((seg * N_TRIALS + slot_t) * WRITER_CTAS + cta_slot) * BLOCK_SIZE
            offs = flat_base + lanes
            expected_vals = (round_tag + offs).to(tl.int32)
            tl.store(peer_payload_ptr + offs, expected_vals)

        __syncthreads()
        if thread_idx == 0:
            value = atomic_add(counter_ptr + trial, 1, scope="gpu", semantic="relaxed")
            if value == npid - 1:
                st(peer_signal_ptr + trial, 1, scope="sys", semantic="relaxed")
        __syncthreads()


@triton_dist.jit
def d4_ring_signal_wait_reader_kernel(
    symm_payload_ptr,
    symm_signal_ptr,
    symm_ready_ptr,
    reader_counter_ptr,
    warmup_sink_ptr,
    captured_ptr,
    peer,
    N_TRIALS: tl.constexpr,
    N_SEGMENTS: tl.constexpr,
    WRITER_CTAS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    WINDOW_STRIDE: tl.constexpr,
    CTA_STRIDE: tl.constexpr,
    SEG_ORDER_STRIDE: tl.constexpr,
):
    """Reader matching `moe_reduce_rs_fixed.py:688-691` (A22): `signal_wait_until` + `__syncthreads()`."""
    pid = tl.program_id(axis=0)
    npid = tl.num_programs(axis=0)
    thread_idx = tid(0)
    read_pid = (pid + 1) % WRITER_CTAS
    lanes = tl.arange(0, BLOCK_SIZE)

    for trial in tl.range(0, N_TRIALS, step=1, loop_unroll_factor=1):
        # Phase 1: pre-warm this CTA's SM L1 cache (8 KiB slice) with pre-trial initial sentinels.
        for step in tl.range(0, N_SEGMENTS, step=1, loop_unroll_factor=1):
            seg = ((step + read_pid) * SEG_ORDER_STRIDE) % N_SEGMENTS
            slot_t = (trial + seg * WINDOW_STRIDE) % N_TRIALS
            cta_slot = (read_pid + seg * CTA_STRIDE + trial) % WRITER_CTAS
            flat_base = ((seg * N_TRIALS + slot_t) * WRITER_CTAS + cta_slot) * BLOCK_SIZE
            offs = flat_base + lanes
            warm_vals = tl.load(symm_payload_ptr + offs)
            tl.store(warmup_sink_ptr + offs, warm_vals)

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
        __syncthreads()

        # Phase 3: load P2P payload in reverse segment order (freshest remote writes first).
        for rev_idx in tl.range(0, N_SEGMENTS, step=1, loop_unroll_factor=1):
            step = N_SEGMENTS - 1 - rev_idx
            seg = ((step + read_pid) * SEG_ORDER_STRIDE) % N_SEGMENTS
            slot_t = (trial + seg * WINDOW_STRIDE) % N_TRIALS
            cta_slot = (read_pid + seg * CTA_STRIDE + trial) % WRITER_CTAS
            flat_base = ((seg * N_TRIALS + slot_t) * WRITER_CTAS + cta_slot) * BLOCK_SIZE
            offs = flat_base + lanes
            obs_vals = tl.load(symm_payload_ptr + offs)
            tl.store(captured_ptr + offs, obs_vals)


@triton_dist.jit
def d4_ring_relaxed_poll_reader_kernel(
    symm_payload_ptr,
    symm_signal_ptr,
    symm_ready_ptr,
    reader_counter_ptr,
    warmup_sink_ptr,
    captured_ptr,
    peer,
    N_TRIALS: tl.constexpr,
    N_SEGMENTS: tl.constexpr,
    WRITER_CTAS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    WINDOW_STRIDE: tl.constexpr,
    CTA_STRIDE: tl.constexpr,
    SEG_ORDER_STRIDE: tl.constexpr,
):
    """Negative control 3 reader: relaxed system-scope spin-poll with no post-wait fence."""
    pid = tl.program_id(axis=0)
    npid = tl.num_programs(axis=0)
    thread_idx = tid(0)
    read_pid = (pid + 1) % WRITER_CTAS
    lanes = tl.arange(0, BLOCK_SIZE)

    for trial in tl.range(0, N_TRIALS, step=1, loop_unroll_factor=1):
        # Phase 1: pre-warm this CTA's SM L1 cache (8 KiB slice) with pre-trial initial sentinels.
        for step in tl.range(0, N_SEGMENTS, step=1, loop_unroll_factor=1):
            seg = ((step + read_pid) * SEG_ORDER_STRIDE) % N_SEGMENTS
            slot_t = (trial + seg * WINDOW_STRIDE) % N_TRIALS
            cta_slot = (read_pid + seg * CTA_STRIDE + trial) % WRITER_CTAS
            flat_base = ((seg * N_TRIALS + slot_t) * WRITER_CTAS + cta_slot) * BLOCK_SIZE
            offs = flat_base + lanes
            warm_vals = tl.load(symm_payload_ptr + offs)
            tl.store(warmup_sink_ptr + offs, warm_vals)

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

        # Phase 2: relaxed spin-wait on peer signal (no acquire fence, no signal_wait_until).
        if thread_idx == 0:
            while ld(symm_signal_ptr + trial, scope="sys", semantic="relaxed") != 1:
                pass
        __syncthreads()

        # Phase 3: load P2P payload in reverse segment order (freshest remote writes first).
        for rev_idx in tl.range(0, N_SEGMENTS, step=1, loop_unroll_factor=1):
            step = N_SEGMENTS - 1 - rev_idx
            seg = ((step + read_pid) * SEG_ORDER_STRIDE) % N_SEGMENTS
            slot_t = (trial + seg * WINDOW_STRIDE) % N_TRIALS
            cta_slot = (read_pid + seg * CTA_STRIDE + trial) % WRITER_CTAS
            flat_base = ((seg * N_TRIALS + slot_t) * WRITER_CTAS + cta_slot) * BLOCK_SIZE
            offs = flat_base + lanes
            obs_vals = tl.load(symm_payload_ptr + offs)
            tl.store(captured_ptr + offs, obs_vals)
