"""V3.8's two GPU operations at the repaired T08 ring handoff."""
import importlib

import triton_dist
from triton_dist.language.extra.language_extra import tid, __syncthreads

libshmem_device = importlib.import_module('triton_dist.language.extra.libshmem_device')


@triton_dist.jit
def push(dst, src, size, flag, peer):
    # All threads of this one CTA enter the collective. dst and flag are
    # local symmetric addresses, naming the corresponding slots on peer.
    libshmem_device.putmem_signal_nbi_block(
        dst, src, size, flag, 1, libshmem_device.NVSHMEM_SIGNAL_SET, peer)


@triton_dist.jit
def receive(flag):
    if tid(0) == 0:
        libshmem_device.signal_wait_until(flag, libshmem_device.NVSHMEM_CMP_EQ, 1)
    __syncthreads()
