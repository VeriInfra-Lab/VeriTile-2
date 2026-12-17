"""Per-rank harnesses for protocol-1 GPU batch `tutorials-repaired-001` (Issue #1867).

Runs the repository's repaired tutorial variants for the four tutorials that lack
repaired-variant cases across the five already-announced GPU batches
(`moe-coop-launch-001`, `dist-tutorials-001`, `dist-tutorials-002`,
`tutorial-03-06`, `tutorial-04-08`):

- Tutorial 03 (`launch["tutorial"] == "03"`):
  - `variant == "fixed"`: `bench/dist/tutorials/T03/03-inter-node-allgather-fixed.py`
    (repaired `(WORLD_SIZE,)` zero-initialized signal buffers + pre-kernel barrier).
  - `variant == "chunked"`: `bench/dist/tutorials/T03/03-inter-node-allgather-chunked.py`
    (same host repair plus chunked waiting-CTA peer-polling loops in K3/K4).
- Tutorial 04 (`launch["tutorial"] == "04"`):
  - `bench/dist/tutorials/T04/04-deepseek-infer-all2all-fixed.py`
    (repaired K6 `all_to_all_kernel` with CTA `__syncthreads()` before block puts
    and `libshmem_device.quiet()` + `__syncthreads()` before thread-0 signal_op,
    exercised in default BF16 mode across 3 double-buffered rounds alongside K7).
- Tutorial 06 (`launch["tutorial"] == "06"`):
  - `bench/dist/tutorials/T06/06-inter-node-reduce-scatter-fixed.py`
    (repaired `create_reduce_scater_2d_ctx` selecting `signal_bufs[rank % local_world_size]`,
    exercised directly under both single-node and 2-logical-node launchers).
- Tutorial 08 (`launch["tutorial"] == "08"`):
  - `variant == "mesh_fixed"`: `bench/dist/tutorials/T08/08-overlapping-gemm-reduce-scatter-fixed.py`
    with `bench/dist/tutorials/T08/reduce_scatter_mesh_fixed.py` (repaired K19 `acq_rel`
    producer counter + repaired full-mesh signal zero-init and `wait_for_gemm_shard`
    device acquire before each peer DMA).
  - `variant == "ring_repaired"`: repaired K19 `acq_rel` producer paired with
    `bench/dist/tutorials/T08/ring_reduce_scatter_repaired.py`, which is our own
    newly written single-CTA fused ring, not the upstream form.

Every repaired source file is verified against its pinned SHA-256 digest before
being imported or executed.
"""
import ast
from contextlib import ExitStack
from hashlib import sha256
import importlib.util
import os
from pathlib import Path
import sys
import types

ROOT = Path(__file__).resolve().parents[4]

T03_FIXED_PATH = ROOT / 'bench/dist/tutorials/T03/03-inter-node-allgather-fixed.py'
T03_FIXED_SHA256 = '6bc3b56abfc625930c57e1ecf66a3b645b3b96b1c84e38212df4b7c95aa42717'

T03_CHUNKED_PATH = ROOT / 'bench/dist/tutorials/T03/03-inter-node-allgather-chunked.py'
T03_CHUNKED_SHA256 = 'f4e76ff8c147af8b2e656f02e648baddfa8b1d8e5202601d5a26aecb7a6cddf8'

T04_FIXED_PATH = ROOT / 'bench/dist/tutorials/T04/04-deepseek-infer-all2all-fixed.py'
T04_FIXED_SHA256 = '6fee72d650122a7c89fa30001a29754eeb40101512c12908ee3eaadc605fb1bc'

T06_FIXED_PATH = ROOT / 'bench/dist/tutorials/T06/06-inter-node-reduce-scatter-fixed.py'
T06_FIXED_SHA256 = '9231acae376314d08fcff940ed69b5bc46d492ebdc008d41068db5a3d85fac01'

T08_MESH_FIXED_PATH = ROOT / 'bench/dist/tutorials/T08/08-overlapping-gemm-reduce-scatter-fixed.py'
T08_MESH_FIXED_SHA256 = 'd67ddde98c21d3583e2bde0f6898fbfd06a01750c19b2e561ad961e9f3dc9663'

T08_RS_MESH_FIXED_PATH = ROOT / 'bench/dist/tutorials/T08/reduce_scatter_mesh_fixed.py'
T08_RS_MESH_FIXED_SHA256 = '35217a592afccdb310ce0e9b0e51feaf124bb61e62b40fc15c250d2cf3903378'

# Our own newly written single-CTA fused ring, not the upstream form.
T08_RING_REPAIRED_PATH = ROOT / 'bench/dist/tutorials/T08/ring_reduce_scatter_repaired.py'
T08_RING_REPAIRED_SHA256 = 'bfc93f0575903aefa63236528b56526d99df6739eff05c396abe0b40eedbc962'


def verify_pinned_file(path, expected_sha256, label):
    """Verify the SHA-256 of a pinned repaired tutorial source file before loading it."""
    path = Path(path)
    actual = sha256(path.read_bytes()).hexdigest()
    if actual != expected_sha256:
        raise ValueError(
            f'{label} SHA-256 mismatch: expected {expected_sha256}, got {actual}'
        )
    return path


def load_definitions(path, expected_sha256, module_name, label):
    """Load only top-level imports, classes, and functions from a script without `__main__` guard.

    Preserves filename and line numbers so Triton's `inspect.getsource` reads the
    unchanged source text of each `@triton_dist.jit` kernel.
    """
    verified = verify_pinned_file(path, expected_sha256, label)
    tree = ast.parse(verified.read_bytes(), str(verified))
    tree.body = [
        node for node in tree.body
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.ClassDef, ast.FunctionDef))
    ]
    module = types.ModuleType(module_name)
    module.__file__ = str(verified)
    sys.modules[module_name] = module
    exec(compile(tree, str(verified), 'exec'), module.__dict__)
    return module


def load_module(path, expected_sha256, module_name, label):
    """Verify SHA-256 and import a guarded tutorial or helper module."""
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
        f'tutorials-repaired-001 rank {seen[0]}/{seen[1]}: '
        f'LOCAL_WORLD_SIZE={local} nodes={seen[3]} LOCAL_RANK={local_rank} device={device}',
        flush=True,
    )
    return world, local


def run_t03(rank, ranks, inputs, outputs, launch):
    """Run repaired Tutorial 03 (`fixed` or `chunked`) push_1d or push_2d all-gather."""
    if ranks != 2 or rank not in (0, 1):
        raise ValueError(f'T03 repaired batch expects ranks=2, got rank={rank}, ranks={ranks}')
    variant = launch.get('variant')
    kernel = launch.get('kernel')
    if variant not in ('fixed', 'chunked'):
        raise ValueError(f'unsupported T03 variant {variant!r}; expected "fixed" or "chunked"')
    if kernel not in ('push_1d', 'push_2d'):
        raise ValueError(f'unsupported T03 kernel {kernel!r}; expected "push_1d" or "push_2d"')

    import torch
    from triton_dist.utils import (
        NVSHMEM_SIGNAL_DTYPE,
        finalize_distributed,
        initialize_distributed,
        nvshmem_barrier_all_on_stream,
        nvshmem_create_tensor,
        nvshmem_free_tensor_sync,
    )

    if variant == 'fixed':
        mod = load_definitions(
            T03_FIXED_PATH, T03_FIXED_SHA256,
            'tutorials_repaired_001_t03_fixed', 'T03 fixed tutorial',
        )
    else:
        mod = load_definitions(
            T03_CHUNKED_PATH, T03_CHUNKED_SHA256,
            'tutorials_repaired_001_t03_chunked', 'T03 chunked tutorial',
        )

    group = initialize_distributed()
    try:
        if (group.rank(), group.size()) != (rank, ranks):
            raise ValueError('T03 runtime rank/world disagrees with launcher')
        world, local = record_topology(torch, group, outputs)

        x = inputs['x']
        if x.numel() % world != 0:
            raise ValueError(f'T03 input length {x.numel()} not divisible by world={world}')
        segment = x.numel() // world
        own = slice(rank * segment, (rank + 1) * segment)

        with ExitStack() as resources:
            buffer = nvshmem_create_tensor((x.numel(),), torch.int8)
            resources.callback(nvshmem_free_tensor_sync, buffer)
            # Repaired host allocation: (WORLD_SIZE,) zero-initialized signal words per bank.
            signals = []
            for _ in range(2):
                sig = nvshmem_create_tensor((world,), NVSHMEM_SIGNAL_DTYPE).zero_()
                resources.callback(nvshmem_free_tensor_sync, sig)
                signals.append(sig)

            buffer.copy_(outputs['gathered'])  # sentinel in all remote segments
            buffer[own].copy_(x[own])
            stream = torch.cuda.current_stream()
            nvshmem_barrier_all_on_stream(stream)

            ctx = mod.AllGatherContext(
                rank=group.rank(),
                node=rank // local,
                num_ranks=world,
                num_nodes=world // local,
                symm_signals=signals,
                signal_value=10,
            )
            getattr(mod, 'all_gather_' + kernel)(ctx, buffer)
            nvshmem_barrier_all_on_stream(stream)
            torch.cuda.synchronize()
            outputs['gathered'].copy_(buffer)
            print(f'tutorials-repaired-001 T03/{variant} rank {rank}: all_gather_{kernel} returned', flush=True)
    finally:
        finalize_distributed()


def run_t04(rank, ranks, inputs, outputs, launch):
    """Run repaired Tutorial 04 (`04-deepseek-infer-all2all-fixed.py`) in default BF16 mode."""
    if ranks != 2 or rank not in (0, 1):
        raise ValueError(f'T04 repaired batch expects ranks=2, got rank={rank}, ranks={ranks}')
    m = int(launch['M'])
    n = int(launch['N'])
    g = int(launch['G'])
    topk = int(launch['topk'])
    rounds = int(launch['rounds'])
    online_quant = bool(launch.get('online_quant_fp8', False))
    if online_quant:
        raise ValueError('tutorials-repaired-001 runs Tutorial 04 in default BF16 mode (online_quant_fp8=False)')
    if g % ranks != 0 or n % 128 != 0 or rounds < 1:
        raise ValueError(f'invalid T04 geometry: M={m}, N={n}, G={g}, topk={topk}, rounds={rounds}')
    epr = g // ranks
    max_m = m * topk
    num_groups = n // 128
    bn = 1 << (n - 1).bit_length()

    import torch
    from triton_dist.utils import (
        NVSHMEM_SIGNAL_DTYPE,
        finalize_distributed,
        initialize_distributed,
        nvshmem_barrier_all_on_stream,
        nvshmem_create_tensor,
        nvshmem_free_tensor_sync,
    )

    mod = load_module(
        T04_FIXED_PATH, T04_FIXED_SHA256,
        'tutorials_repaired_001_t04_fixed', 'T04 fixed tutorial',
    )

    group = initialize_distributed()
    try:
        if (group.rank(), group.size()) != (rank, ranks):
            raise ValueError('T04 runtime rank/world disagrees with launcher')
        record_topology(torch, group, outputs)

        tokens = inputs['tokens'][rank].contiguous()
        exp_indices = inputs['exp_indices'][rank].contiguous()
        if tuple(tokens.shape) != (m, n) or tuple(exp_indices.shape) != (m, topk):
            raise ValueError(f'unexpected T04 input shapes: tokens={tokens.shape}, exp_indices={exp_indices.shape}')

        splits = torch.bincount(exp_indices.view(-1), minlength=g).to(torch.int32)
        split_cumsum = mod.splits_to_cumsum(splits)
        gather_idx = mod.calc_gather_index(exp_indices, 0, max_m)
        outputs['gather_index'].copy_(gather_idx.to(torch.int32))
        scattered_input = torch.index_select(tokens, dim=0, index=gather_idx).contiguous()

        with ExitStack() as resources:
            def alloc(shape, dtype):
                tensor = nvshmem_create_tensor(shape, dtype)
                resources.callback(nvshmem_free_tensor_sync, tensor)
                return tensor.zero_()

            send_buf = alloc([max_m, n], torch.bfloat16)
            recv_buf = alloc([ranks * max_m * 2, n], torch.bfloat16)
            scale_send_buf = alloc([max_m, num_groups], torch.float32)
            scale_recv_buf = alloc([ranks * max_m * 2, num_groups], torch.float32)
            split_send_buf = alloc([g + ranks], torch.int32)
            split_recv_buf = alloc([(g + ranks) * 2], torch.int32)
            signal_buf = alloc([ranks * 2], NVSHMEM_SIGNAL_DTYPE)

            stream = torch.cuda.current_stream()
            nvshmem_barrier_all_on_stream(stream)

            grid = (ranks,)
            kwargs = {
                'ONLINE_QUANT_FP8': False,
                'FP8_GSIZE': 128,
                'WORLD_SIZE': ranks,
                'HIDDEN': n,
                'MAX_M': max_m,
                'NUM_TOT_EXPERTS': g,
                'BN': bn,
            }
            act_pos = 1
            for rnd in range(1, rounds + 1):
                act_pos ^= 1
                mod.all_to_all_kernel[grid](
                    scattered_input,
                    send_buf,
                    recv_buf,
                    scale_send_buf,
                    scale_recv_buf,
                    split_send_buf,
                    split_recv_buf,
                    signal_buf,
                    split_cumsum,
                    recv_offset=None,
                    rank=rank,
                    call_count=rnd * 2,
                    act_pos=act_pos,
                    MODE=0,
                    **kwargs,
                )
                split_buf_st, split_buf_size = act_pos * (g + ranks), g + ranks
                data_buf_st, data_buf_size = act_pos * (ranks * max_m), ranks * max_m
                dis_splits_buf = split_recv_buf[split_buf_st:split_buf_st + split_buf_size]
                dis_tokens_buf = recv_buf[data_buf_st:data_buf_st + data_buf_size, :]

                idx = torch.arange(1, ranks + 1, device=dis_splits_buf.device) * (epr + 1) - 1
                combine_offset = dis_splits_buf[idx]
                combine_send_splits = dis_splits_buf.reshape(ranks, -1)[:, :epr].flatten()
                num_tokens_from_each_rank = combine_send_splits.reshape(ranks, -1).sum(dim=1).tolist()

                if rnd == rounds:
                    outputs['dispatch_splits'].copy_(dis_splits_buf)
                    outputs['dispatch_buf'].copy_(dis_tokens_buf)

                off, token_vec = 0, []
                for ntk in num_tokens_from_each_rank:
                    token_vec.append(dis_tokens_buf[off:off + ntk])
                    off += max_m
                dispatched_tokens = torch.concat(token_vec)
                combine_splits_cumsum = mod.splits_to_cumsum(combine_send_splits)

                mod.all_to_all_kernel[grid](
                    dispatched_tokens,
                    recv_buf,
                    send_buf,
                    scale_recv_buf,
                    scale_send_buf,
                    split_recv_buf,
                    split_send_buf,
                    signal_buf,
                    combine_splits_cumsum,
                    recv_offset=combine_offset,
                    rank=rank,
                    call_count=rnd * 2 + 1,
                    act_pos=act_pos,
                    MODE=1,
                    **kwargs,
                )

            nvshmem_barrier_all_on_stream(stream)
            torch.cuda.synchronize()
            outputs['combined'].copy_(send_buf[:max_m])
    finally:
        finalize_distributed()


def run_t06(rank, ranks, inputs, outputs, launch):
    """Run repaired Tutorial 06 (`06-inter-node-reduce-scatter-fixed.py`) with its repaired context."""
    if ranks != 2 or rank not in (0, 1):
        raise ValueError(f'T06 repaired batch expects ranks=2, got rank={rank}, ranks={ranks}')

    import torch
    from triton_dist.utils import (
        finalize_distributed,
        initialize_distributed,
        nvshmem_barrier_all_on_stream,
        supports_p2p_native_atomic,
    )

    mod = load_module(
        T06_FIXED_PATH, T06_FIXED_SHA256,
        'tutorials_repaired_001_t06_fixed', 'T06 fixed tutorial',
    )

    group = initialize_distributed()
    try:
        if (group.rank(), group.size()) != (rank, ranks):
            raise ValueError('T06 runtime rank/world disagrees with launcher')
        world, local = record_topology(torch, group, outputs)

        x = inputs['x'][rank].to(torch.bfloat16).contiguous()
        m, n = x.shape
        if m % world != 0:
            raise ValueError(f'T06 input rows {m} not divisible by world={world}')

        # Directly exercises the repaired `signal_bufs[rank % local_world_size]` line
        # under both single-node (local=2) and 2-logical-node (local=1) launches.
        ctx = mod.create_reduce_scater_2d_ctx(
            m, n, rank, world, local, x.dtype, overlap_with_gemm=False,
        )
        try:
            team = [
                ctx.barrier.local_rank,
                ctx.barrier.num_local_ranks,
                int(supports_p2p_native_atomic()),
            ]
            outputs['barrier'].copy_(torch.tensor(team, dtype=torch.int32))
            print(f'tutorials-repaired-001 T06/fixed rank {rank}: barrier report {team}', flush=True)

            stream = torch.cuda.current_stream()
            nvshmem_barrier_all_on_stream(stream)
            reduced = mod.reduce_scatter_2d_op(x, ctx)
            nvshmem_barrier_all_on_stream(stream)
            torch.cuda.synchronize()
            outputs['reduced'].copy_(reduced)
            print(f'tutorials-repaired-001 T06/fixed rank {rank}: reduce_scatter_2d_op returned', flush=True)
        finally:
            ctx.finalize()
            if hasattr(ctx, 'barrier') and hasattr(ctx.barrier, 'finalize'):
                ctx.barrier.finalize()
    finally:
        finalize_distributed()


def _validate_t08_geometry(rank, ranks, launch):
    if ranks != 2 or rank not in (0, 1):
        raise ValueError(f'T08 repaired batch expects ranks=2, got rank={rank}, ranks={ranks}')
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
        raise ValueError(f'invalid T08 geometry: M={m}, N={n}, K_local={k_local}, BLOCK_M={block_m}')
    return m, n, k_local, block_m, block_n, block_k, group_m, stages, row_repeat, col_repeat


def _load_t08_mesh_fixed_module():
    """Load SHA-256-verified `reduce_scatter_mesh_fixed` then `08-overlapping-gemm-reduce-scatter-fixed`."""
    load_module(
        T08_RS_MESH_FIXED_PATH, T08_RS_MESH_FIXED_SHA256,
        'reduce_scatter_mesh_fixed', 'T08 repaired full-mesh helper',
    )
    return load_module(
        T08_MESH_FIXED_PATH, T08_MESH_FIXED_SHA256,
        'tutorials_repaired_001_t08_mesh_fixed', 'T08 mesh-fixed tutorial',
    )


def run_t08_mesh_fixed(rank, ranks, inputs, outputs, launch):
    """Run repaired Tutorial 08 full-mesh variant (`08-overlapping-gemm-reduce-scatter-fixed.py` + `reduce_scatter_mesh_fixed.py`)."""
    m, n, k_local, block_m, block_n, block_k, group_m, stages, row_repeat, col_repeat = (
        _validate_t08_geometry(rank, ranks, launch)
    )

    import torch
    from triton_dist import nv_utils
    from triton_dist.utils import (
        finalize_distributed,
        initialize_distributed,
        nvshmem_barrier_all_on_stream,
    )

    mod = _load_t08_mesh_fixed_module()

    group = initialize_distributed()
    try:
        if (group.rank(), group.size()) != (rank, ranks):
            raise ValueError('T08 mesh_fixed runtime rank/world disagrees with launcher')
        _, local = record_topology(torch, group, outputs)
        print(
            f'tutorials-repaired-001 T08/mesh_fixed rank {rank}: '
            f'has_fullmesh_nvlink()={nv_utils.has_fullmesh_nvlink()}',
            flush=True,
        )

        a_logical = inputs['A'][rank]
        b_logical = inputs['B'][rank]
        if a_logical.shape[0] * row_repeat != m or b_logical.shape[0] * col_repeat != n:
            raise ValueError(f'T08 band expansion mismatch: A={a_logical.shape}, B={b_logical.shape}')
        if a_logical.shape[1] != k_local or b_logical.shape[1] != k_local:
            raise ValueError(f'T08 K_local mismatch: expected {k_local}')

        a = a_logical.repeat_interleave(row_repeat, dim=0).contiguous()
        b = b_logical.repeat_interleave(col_repeat, dim=0).contiguous()

        rs_stream = torch.cuda.Stream(priority=-1)
        # Repaired `reduce_scatter_mesh_fixed.create_reduce_scater_2d_ctx` zero-fills both
        # signal halves and barriers before returning; no manual pre-call reset is needed.
        ctx = mod.create_gemm_rs_context(
            m, n, rank, ranks, local, torch.bfloat16, rs_stream,
            BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k, GROUP_M=group_m, stages=stages,
        )
        try:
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


def run_t08_ring_repaired(rank, ranks, inputs, outputs, launch):
    """Run repaired Tutorial 08 K19 `acq_rel` producer with `ring_reduce_scatter_repaired.py`.

    `bench/dist/tutorials/T08/ring_reduce_scatter_repaired.py` is our own newly
    written single-CTA fused ring, not the upstream form.
    """
    m, n, k_local, block_m, block_n, block_k, group_m, stages, row_repeat, col_repeat = (
        _validate_t08_geometry(rank, ranks, launch)
    )
    ring_block_size = int(launch.get('ring_block_size', 1024))
    if ring_block_size <= 0 or (ring_block_size & (ring_block_size - 1)) != 0:
        raise ValueError(f'T08 ring_block_size must be a positive power of 2, got {ring_block_size!r}')

    import torch
    from triton_dist.utils import (
        NVSHMEM_SIGNAL_DTYPE,
        finalize_distributed,
        initialize_distributed,
        nvshmem_barrier_all_on_stream,
        nvshmem_create_tensor,
        nvshmem_free_tensor_sync,
    )

    t08_prod = _load_t08_mesh_fixed_module()
    t08_ring = load_module(
        T08_RING_REPAIRED_PATH, T08_RING_REPAIRED_SHA256,
        'tutorials_repaired_001_t08_ring_repaired',
        'T08 repaired ring (our own newly written single-CTA fused ring, not the upstream form)',
    )

    group = initialize_distributed()
    try:
        if (group.rank(), group.size()) != (rank, ranks):
            raise ValueError('T08 ring_repaired runtime rank/world disagrees with launcher')
        _, local = record_topology(torch, group, outputs)
        print(
            f'tutorials-repaired-001 T08/ring_repaired rank {rank}: '
            f'running our own newly written single-CTA fused ring (not the upstream form), '
            f'block_size={ring_block_size}',
            flush=True,
        )

        a_logical = inputs['A'][rank]
        b_logical = inputs['B'][rank]
        if a_logical.shape[0] * row_repeat != m or b_logical.shape[0] * col_repeat != n:
            raise ValueError(f'T08 band expansion mismatch: A={a_logical.shape}, B={b_logical.shape}')
        if a_logical.shape[1] != k_local or b_logical.shape[1] != k_local:
            raise ValueError(f'T08 K_local mismatch: expected {k_local}')

        a = a_logical.repeat_interleave(row_repeat, dim=0).contiguous()
        b = b_logical.repeat_interleave(col_repeat, dim=0).contiguous()

        num_gemm_sms = max(1, torch.cuda.get_device_properties('cuda').multi_processor_count - 1)
        rs_stream = torch.cuda.Stream(priority=-1)

        with ExitStack() as resources:
            def alloc(shape, dtype):
                tensor = nvshmem_create_tensor(shape, dtype)
                resources.callback(nvshmem_free_tensor_sync, tensor)
                return tensor

            gemm_out = alloc((m, n), torch.bfloat16)
            input_flag = alloc((ranks,), NVSHMEM_SIGNAL_DTYPE).fill_(0)
            symm_reduce = alloc((m, n), torch.bfloat16)
            symm_reduce_flag = alloc((ranks,), NVSHMEM_SIGNAL_DTYPE).fill_(0)

            workspace = torch.zeros((ranks,), dtype=torch.int32, device=a.device)
            out_buf = torch.empty((m // ranks, n), dtype=torch.bfloat16, device=a.device)

            current_stream = torch.cuda.current_stream()
            nvshmem_barrier_all_on_stream(current_stream)
            # rs_stream waits for the cleared-flags barrier, then overlaps with the K19 producer.
            rs_stream.wait_stream(current_stream)

            t08_prod.gemm_rs_producer_persistent(
                a,
                b,
                gemm_out,
                input_flag,
                workspace,
                ranks,
                local,
                num_gemm_sms,
                BLOCK_SIZE_M=block_m,
                BLOCK_SIZE_N=block_n,
                BLOCK_SIZE_K=block_k,
                GROUP_SIZE_M=group_m,
                STAGES=stages,
            )
            reduced = t08_ring.reduce_scatter_ring_fused_op(
                rank,
                ranks,
                gemm_out,
                input_flag,
                symm_reduce,
                symm_reduce_flag,
                output=out_buf,
                rs_stream=rs_stream,
                block_size=ring_block_size,
            )

            current_stream.wait_stream(rs_stream)
            nvshmem_barrier_all_on_stream(current_stream)
            torch.cuda.synchronize()
            outputs['reduced'].copy_(reduced)
    finally:
        finalize_distributed()


def run(rank, ranks, inputs, outputs, launch):
    """Per-rank gpurun entrypoint dispatching repaired T03, T04, T06, and T08 tests."""
    tutorial = launch.get('tutorial')
    if tutorial == '03':
        return run_t03(rank, ranks, inputs, outputs, launch)
    if tutorial == '04':
        return run_t04(rank, ranks, inputs, outputs, launch)
    if tutorial == '06':
        return run_t06(rank, ranks, inputs, outputs, launch)
    if tutorial == '08':
        variant = launch.get('variant')
        if variant == 'mesh_fixed':
            return run_t08_mesh_fixed(rank, ranks, inputs, outputs, launch)
        if variant == 'ring_repaired':
            return run_t08_ring_repaired(rank, ranks, inputs, outputs, launch)
        raise ValueError(
            f'unsupported T08 variant {variant!r}; expected "mesh_fixed" or "ring_repaired"'
        )
    raise ValueError(f'unsupported tutorial selector {tutorial!r}; expected "03", "04", "06", or "08"')
