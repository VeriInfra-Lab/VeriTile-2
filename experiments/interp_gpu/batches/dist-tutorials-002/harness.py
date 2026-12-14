"""Per-rank harnesses for batch `dist-tutorials-002` (Tutorials 05 and 07).

Both entries verify the SHA-256 of the pinned repaired tutorial source file in
this repository before importing and launching it on a single-node NVLink group
(2..8 local ranks, one GPU per rank).

- `run_t05`: loads `bench/dist/tutorials/T05/05-intra-node-reduce-scatter-fixed.py`
  and runs `reduce_scatter_intra_node` on `inputs['x'][rank]` (optionally cast
  from int8 to bfloat16), writing the rank's `[rows, N]` bfloat16 output into
  `outputs['reduced']`.
- `run_t07`: loads `bench/dist/tutorials/T07/07-overlapping-allgather-gemm-fixed.py`
  and runs the repaired single-family NVSHMEM overlapping producer/consumer
  all-gather + persistent GEMM (`publish_ready`, `put_segment_signal` on a
  dedicated producer stream, and `kernel_consumer_gemm_persistent` on the
  current stream), writing `[ranks * rows, N_per_rank]` fp16 output into
  `outputs['C']`.
"""
from hashlib import sha256
import importlib.util
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[4]

T05_PATH = ROOT / 'bench/dist/tutorials/T05/05-intra-node-reduce-scatter-fixed.py'
T05_SHA256 = '417acfcb23b6ba3bd0d15d0c0d1160d820af02583382b731cc3e473799351881'

T07_PATH = ROOT / 'bench/dist/tutorials/T07/07-overlapping-allgather-gemm-fixed.py'
T07_SHA256 = 'b65dedaed6d147c6b2a2cc9f7f4512e59feebd652a937872155ea211512e73bf'


def verify_pinned_file(path, expected_sha256, label):
    """Verify the SHA-256 of a pinned tutorial source file before loading it."""
    digest = sha256(Path(path).read_bytes()).hexdigest()
    if digest != expected_sha256:
        raise ValueError(f'{label} SHA-256 mismatch: expected {expected_sha256}, got {digest}')
    return digest


def _load_module(path, expected_sha256, module_name, label):
    verify_pinned_file(path, expected_sha256, label)
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f'could not create module spec for {label}')
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _validate_single_node_env(rank, ranks, label):
    if not (2 <= ranks <= 8) or not (0 <= rank < ranks):
        raise ValueError(f'{label} requires 2..8 ranks and 0 <= rank < ranks (got rank={rank}, ranks={ranks})')
    local_world = int(os.environ['LOCAL_WORLD_SIZE'])
    local_rank = int(os.environ['LOCAL_RANK'])
    if local_world != ranks or local_rank != rank:
        raise ValueError(
            f'{label} expects single-node launch with LOCAL_WORLD_SIZE==WORLD_SIZE and LOCAL_RANK==RANK '
            f'(got local_rank={local_rank}, local_world={local_world}, rank={rank}, ranks={ranks})'
        )


def _validate_t05(torch, rank, ranks, inputs, outputs, launch):
    _validate_single_node_env(rank, ranks, 'T05')
    if launch.get('tutorial') != 'T05':
        raise ValueError(f"unexpected T05 launch tutorial marker: {launch.get('tutorial')!r}")
    rows = launch['rows']
    n = launch['N']
    input_cast = launch.get('input_cast')
    if type(rows) is not int or rows <= 0 or type(n) is not int or n <= 0 or (n * 2) % 16 != 0:
        raise ValueError('T05 requires positive rows and 16-byte TMA-aligned bfloat16 row width N')
    if input_cast not in (None, 'bf16'):
        raise ValueError(f'unsupported T05 input_cast: {input_cast!r}')
    expected_in_dtype = torch.int8 if input_cast == 'bf16' else torch.bfloat16
    x = inputs['x']
    out = outputs['reduced']
    if (tuple(x.shape) != (ranks, ranks * rows, n) or x.dtype != expected_in_dtype or not x.is_contiguous()):
        raise ValueError(f'T05 input x must be contiguous {expected_in_dtype} of shape {(ranks, ranks * rows, n)}')
    if (tuple(out.shape) != (rows, n) or out.dtype != torch.bfloat16 or out.device != x.device
            or not out.is_contiguous()):
        raise ValueError(f'T05 output reduced must be contiguous bfloat16 of shape {(rows, n)} on input device')


def _validate_t07(torch, rank, ranks, inputs, outputs, launch):
    _validate_single_node_env(rank, ranks, 'T07')
    if launch.get('tutorial') != 'T07':
        raise ValueError(f"unexpected T07 launch tutorial marker: {launch.get('tutorial')!r}")
    rows = launch['rows']
    n = launch['N_per_rank']
    k = launch['K']
    expected_keys = {
        'tutorial', 'rows', 'N_per_rank', 'K', 'BLOCK_M', 'BLOCK_N', 'BLOCK_K',
        'group_size_m', 'num_warps', 'num_stages', 'ready_value', 'NUM_SMS', 'grid',
    }
    if set(launch.keys()) != expected_keys:
        raise ValueError(f'unexpected T07 launch keys: {sorted(launch.keys())}')
    if (min(rows, n, k, launch['BLOCK_M'], launch['BLOCK_N'], launch['BLOCK_K'],
            launch['group_size_m'], launch['num_warps'], launch['num_stages'],
            launch['ready_value'], launch['NUM_SMS']) <= 0
            or (k * 2) % 16 != 0 or (n * 2) % 16 != 0
            or launch['grid'] != [launch['NUM_SMS']]):
        raise ValueError('T07 launch parameters fail positive/TMA/grid requirements')
    a, b, c = inputs['A'], inputs['B'], outputs['C']
    for tensor, shape in ((a, (ranks, rows, k)), (b, (ranks, n, k)), (c, (ranks * rows, n))):
        if (tuple(tensor.shape) != shape or tensor.dtype != torch.float16
                or tensor.device != a.device or not tensor.is_contiguous()):
            raise ValueError('T07 requires matching contiguous FP16 tensors on one device')


def run_t05(rank, ranks, inputs, outputs, launch):
    """Run pinned repaired Tutorial 05 (intra-node reduce-scatter) on one rank."""
    import torch
    from triton_dist.utils import (
        finalize_distributed,
        initialize_distributed,
        nvshmem_barrier_all_on_stream,
        nvshmem_create_tensor,
        nvshmem_create_tensors,
        nvshmem_free_tensor_sync,
        supports_p2p_native_atomic,
    )

    _validate_t05(torch, rank, ranks, inputs, outputs, launch)
    t05 = _load_module(T05_PATH, T05_SHA256, 'dist_tutorials_002_t05_fixed', 'T05 fixed tutorial')
    group = initialize_distributed()
    try:
        if (group.rank(), group.size()) != (rank, ranks):
            raise ValueError('T05 runtime rank/world disagrees with launcher')
        if not supports_p2p_native_atomic():
            raise RuntimeError('T05 requires native P2P atomic support on the visible GPU pair')
        x = inputs['x'][rank]
        if launch.get('input_cast') == 'bf16':
            x = x.to(torch.bfloat16)
        x = x.contiguous()
        m, n = x.shape
        symm_scatter_bufs = nvshmem_create_tensors([m, n], torch.bfloat16, rank, ranks)
        try:
            symm_sync_buf = nvshmem_create_tensor((ranks,), dtype=torch.int32)
            try:
                symm_sync_buf.fill_(0)
                stream = torch.cuda.current_stream()
                nvshmem_barrier_all_on_stream(stream)
                reduced = t05.reduce_scatter_intra_node(x, symm_scatter_bufs, symm_sync_buf, rank, ranks)
                nvshmem_barrier_all_on_stream(stream)
                torch.cuda.synchronize()
                outputs['reduced'].copy_(reduced)
            finally:
                nvshmem_free_tensor_sync(symm_sync_buf)
        finally:
            nvshmem_free_tensor_sync(symm_scatter_bufs[rank])
    finally:
        finalize_distributed()


def run_t07(rank, ranks, inputs, outputs, launch):
    """Run pinned repaired Tutorial 07 (overlapping all-gather + GEMM) on one rank."""
    import torch
    import triton
    from triton_dist.utils import (
        finalize_distributed,
        initialize_distributed,
        nvshmem_barrier_all_on_stream,
        nvshmem_create_tensor,
        nvshmem_free_tensor_sync,
    )

    _validate_t07(torch, rank, ranks, inputs, outputs, launch)
    t07 = _load_module(T07_PATH, T07_SHA256, 'dist_tutorials_002_t07_fixed', 'T07 fixed tutorial')
    rows, n, k = launch['rows'], launch['N_per_rank'], launch['K']
    m, value = ranks * rows, launch['ready_value']
    a, b = inputs['A'][rank], inputs['B'][rank]
    group = initialize_distributed()
    try:
        if (group.rank(), group.size()) != (rank, ranks):
            raise ValueError('T07 runtime rank/world disagrees with launcher')
        current, producer = torch.cuda.current_stream(), torch.cuda.Stream()
        comm = torch.empty((1,), device=a.device, dtype=torch.int8)
        triton.set_allocator(lambda size, alignment, stream: torch.empty(size, device=a.device, dtype=torch.int8))
        gathered = nvshmem_create_tensor((m, k), torch.float16)
        try:
            ready = nvshmem_create_tensor((ranks,), torch.int64)
            try:
                gathered.zero_()
                ready.zero_()
                gathered[rank * rows:(rank + 1) * rows].copy_(a)
                nvshmem_barrier_all_on_stream(current)
                t07.publish_ready[(1,)](ready[rank:], value, rank)
                producer.wait_stream(current)
                with torch.cuda.stream(producer):
                    for step in range(1, ranks):
                        peer = (rank + ranks - step) % ranks
                        t07.put_segment_signal[(1,)](
                            gathered, ready, rank, rows * k,
                            a.element_size(), value, peer)
                t07.kernel_consumer_gemm_persistent[tuple(launch['grid'])](
                    gathered, b, outputs['C'], m, n, k, rank, ranks, ready, comm,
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
