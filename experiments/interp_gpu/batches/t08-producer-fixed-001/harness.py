"""Per-rank harness for protocol-1 GPU batch `t08-producer-fixed-001` (Issue #1966).

Exercises the intermediate producer-only repaired Tutorial 08 file on its own
alongside the pinned unmodified original Tutorial 08 file as control at the
exact same sizes and inputs:

- `variant == "producer_fixed"`:
  `bench/dist/tutorials/T08/08-overlapping-gemm-reduce-scatter-producer-fixed.py`
  (single-line producer repair changing `tl.atomic_add(..., sem="release", scope="gpu")`
  to `sem="acq_rel"` at the K19 last-arriver counter; keeps the unmodified upstream
  `triton_dist.kernels.nvidia.reduce_scatter` consumer).
- `variant == "original"`:
  `bench/dist/tutorials/T08/08-overlapping-gemm-reduce-scatter.py`
  (unmodified copy of `ByteDance-Seed/Triton-distributed@7908e4ea`
  `tutorials/08-overlapping-gemm-reduce-scatter.py`, keeping both the original
  `sem="release"` K19 producer counter and the unmodified upstream consumer).

Consumer path on one NVLink pair (`ranks=2`, `nnodes=1`, `local_world_size=2`):
both variants call upstream `triton_dist.kernels.nvidia.reduce_scatter.reduce_scatter_2d_op`,
which branches on `has_fullmesh_nvlink()` (`True` on one NVLink pair, entering
`reduce_scatter_for_each_node` with upstream host-driver `cuStreamWaitValue64`
wait W1 and `cudaMemcpyAsync` peer DMA; `False` would enter
`reduce_scatter_for_each_node_ring`). Neither variant uses `reduce_scatter_mesh_fixed.py`
or `ring_reduce_scatter_repaired.py`
(our own newly written single-CTA fused ring, not the upstream form).

Both variants run one call from cleared initial flags (`ctx.rs_ctx.reset_barriers()`
followed by `nvshmem_barrier_all_on_stream`, matching single-call scope Q6(a) and
`tutorial-04-08`). Every repository source file and the installed upstream
`triton_dist.kernels.nvidia.reduce_scatter` module are verified by exact SHA-256
before being imported or executed.
"""
from hashlib import sha256
import importlib
import importlib.util
import os
from pathlib import Path
import sys
import types

ROOT = Path(__file__).resolve().parents[4]

# Pinned repository source files (verified before import).
T08_PRODUCER_FIXED_PATH = ROOT / 'bench/dist/tutorials/T08/08-overlapping-gemm-reduce-scatter-producer-fixed.py'
T08_PRODUCER_FIXED_SHA256 = '80ecffb1e890c95aaf52b8b7301ebe1e1944fefe7f6623c914df33a5a0ae35b2'

T08_ORIGINAL_PATH = ROOT / 'bench/dist/tutorials/T08/08-overlapping-gemm-reduce-scatter.py'
T08_ORIGINAL_SHA256 = 'af627854762a23bc2e6e07dc88d5370efc45c5c905d5c50d63f500f8ffc2b896'

# Pinned installed upstream consumer from Triton-distributed@7908e4ea.
TD_REDUCE_SCATTER_SHA256 = '3704556b50fe5341945b02b1ff28735fdea13e15f08c53f45d647ae9b89ee423'


def import_installed_module(module_name):
    """Import an installed module by dotted name without package-attribute shadowing."""
    mod = importlib.import_module(module_name)
    if not isinstance(mod, types.ModuleType):
        raise ImportError(
            f'{module_name} resolved to non-module object {type(mod).__name__}'
        )
    if not getattr(mod, '__file__', None):
        raise ImportError(f'{module_name} has no __file__ source path')
    return mod


def verify_pinned_file(path, expected_sha256, label):
    """Verify the SHA-256 of a pinned source file before loading or executing it."""
    path = Path(path)
    actual = sha256(path.read_bytes()).hexdigest()
    if actual != expected_sha256:
        raise ValueError(
            f'{label} SHA-256 mismatch: expected {expected_sha256}, got {actual}'
        )
    return path


def load_module(path, expected_sha256, module_name, label):
    """Verify SHA-256 and import a guarded Tutorial 08 module without running `__main__`."""
    verified = verify_pinned_file(path, expected_sha256, label)
    spec = importlib.util.spec_from_file_location(module_name, verified)
    if spec is None or spec.loader is None:
        raise ImportError(f'could not create module spec for {label}')
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def record_topology(torch, group, outputs):
    """Record `[rank, world_size, local_world_size, nnodes, local_rank, device]`."""
    world = int(os.environ['WORLD_SIZE'])
    local = int(os.environ['LOCAL_WORLD_SIZE'])
    local_rank = int(os.environ['LOCAL_RANK'])
    device = torch.cuda.current_device()
    seen = [group.rank(), group.size(), local, world // local, local_rank, device]
    outputs['topology'].copy_(torch.tensor(seen, dtype=torch.int32))
    print(
        f't08-producer-fixed-001 rank {seen[0]}/{seen[1]}: '
        f'LOCAL_WORLD_SIZE={local} nodes={seen[3]} LOCAL_RANK={local_rank} device={device}',
        flush=True,
    )
    return world, local


def _validate_t08_launch(rank, ranks, launch):
    if ranks != 2 or rank not in (0, 1):
        raise ValueError(
            f't08-producer-fixed-001 expects ranks=2, got rank={rank}, ranks={ranks}'
        )
    tutorial = launch.get('tutorial')
    if tutorial != '08':
        raise ValueError(f'unsupported tutorial selector {tutorial!r}; expected "08"')
    variant = launch.get('variant')
    if variant not in ('producer_fixed', 'original'):
        raise ValueError(
            f'unsupported T08 variant {variant!r}; expected "producer_fixed" or "original"'
        )
    m = int(launch['M'])
    n = int(launch['N'])
    k_local = int(launch['K_local'])
    block_m = int(launch['BLOCK_M'])
    block_n = int(launch['BLOCK_N'])
    block_k = int(launch['BLOCK_K'])
    group_m = int(launch['GROUP_M'])
    stages = int(launch['stages'])
    row_repeat = int(launch['row_repeat'])
    col_repeat = int(launch['col_repeat'])
    if m % ranks != 0 or (m // ranks) % block_m != 0 or k_local % 8 != 0 or n % 8 != 0:
        raise ValueError(
            f'invalid T08 geometry: M={m}, N={n}, K_local={k_local}, BLOCK_M={block_m}'
        )
    return (
        variant,
        m,
        n,
        k_local,
        block_m,
        block_n,
        block_k,
        group_m,
        stages,
        row_repeat,
        col_repeat,
    )


def run(rank, ranks, inputs, outputs, launch):
    """Per-rank gpurun entrypoint for `t08/producer_fixed/*` and `t08/original/*`."""
    (
        variant,
        m,
        n,
        k_local,
        block_m,
        block_n,
        block_k,
        group_m,
        stages,
        row_repeat,
        col_repeat,
    ) = _validate_t08_launch(rank, ranks, launch)

    import torch
    from triton_dist import nv_utils
    from triton_dist.utils import (
        finalize_distributed,
        initialize_distributed,
        nvshmem_barrier_all_on_stream,
    )

    # Import by dotted name to avoid package-attribute shadowing on `triton_dist.kernels.nvidia`.
    rs = import_installed_module('triton_dist.kernels.nvidia.reduce_scatter')

    # Verify the installed upstream consumer before loading either T08 variant.
    verify_pinned_file(
        Path(rs.__file__),
        TD_REDUCE_SCATTER_SHA256,
        'installed triton_dist.kernels.nvidia.reduce_scatter',
    )

    if variant == 'producer_fixed':
        mod = load_module(
            T08_PRODUCER_FIXED_PATH,
            T08_PRODUCER_FIXED_SHA256,
            't08_producer_fixed_001_producer_fixed',
            'T08 producer-only repaired tutorial',
        )
    else:
        mod = load_module(
            T08_ORIGINAL_PATH,
            T08_ORIGINAL_SHA256,
            't08_producer_fixed_001_original',
            'T08 pinned original tutorial',
        )

    # Confirm the loaded tutorial actually invokes the verified upstream consumer.
    if (
        getattr(mod, 'create_reduce_scater_2d_ctx', None) is not rs.create_reduce_scater_2d_ctx
        or getattr(mod, 'reduce_scatter_2d_op', None) is not rs.reduce_scatter_2d_op
    ):
        raise ValueError(
            f'T08/{variant} did not bind upstream triton_dist.kernels.nvidia.reduce_scatter'
        )

    group = initialize_distributed()
    try:
        if (group.rank(), group.size()) != (rank, ranks):
            raise ValueError(f'T08/{variant} runtime rank/world disagrees with launcher')
        world, local = record_topology(torch, group, outputs)
        if world != local:
            raise ValueError(
                f't08-producer-fixed-001 requires single-node (nnodes=1, world==local), '
                f'got world={world}, local={local}'
            )
        fullmesh = bool(nv_utils.has_fullmesh_nvlink())
        consumer_path = (
            'reduce_scatter_for_each_node' if fullmesh else 'reduce_scatter_for_each_node_ring'
        )
        print(
            f't08-producer-fixed-001 T08/{variant} rank {rank}: '
            f'has_fullmesh_nvlink()={fullmesh} consumer_path={consumer_path}',
            flush=True,
        )

        a_logical = inputs['A'][rank]
        b_logical = inputs['B'][rank]
        if a_logical.shape[0] * row_repeat != m or b_logical.shape[0] * col_repeat != n:
            raise ValueError(
                f'T08 band expansion mismatch: A={a_logical.shape}, B={b_logical.shape}'
            )
        if a_logical.shape[1] != k_local or b_logical.shape[1] != k_local:
            raise ValueError(f'T08 K_local mismatch: expected {k_local}')

        a = a_logical.repeat_interleave(row_repeat, dim=0).contiguous()
        b = b_logical.repeat_interleave(col_repeat, dim=0).contiguous()

        rs_stream = torch.cuda.Stream(priority=-1)
        ctx = mod.create_gemm_rs_context(
            m,
            n,
            rank,
            ranks,
            local,
            torch.bfloat16,
            rs_stream,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            GROUP_M=group_m,
            stages=stages,
        )
        try:
            # Establish cleared initial flags for single-call scope (owner Q6(a)),
            # matching `tutorial-04-08`: upstream `create_reduce_scater_2d_ctx` has
            # no first-use zero fill (candidate finding N4).
            ctx.rs_ctx.reset_barriers()
            stream = torch.cuda.current_stream()
            nvshmem_barrier_all_on_stream(stream)
            reduced = mod.gemm_rs_multi_node(a, b, ctx)
            nvshmem_barrier_all_on_stream(stream)
            torch.cuda.synchronize()
            outputs['reduced'].copy_(reduced)
        finally:
            ctx.finalize()
            if hasattr(ctx.rs_ctx, 'barrier') and hasattr(ctx.rs_ctx.barrier, 'finalize'):
                ctx.rs_ctx.barrier.finalize()
    finally:
        finalize_distributed()
