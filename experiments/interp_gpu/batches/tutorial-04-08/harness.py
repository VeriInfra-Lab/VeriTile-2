"""Per-rank harness for the `tutorial-04-08` two-GPU `dist` batch.

Runs the unmodified pinned kernels of Triton-distributed `7908e4ea`:
- Tutorial 04 (`04-deepseek-infer-all2all.py`): K7 `calc_gather_index` and K6
  `all_to_all_kernel` BF16 dispatch/combine across double-buffered rounds.
- Tutorial 08 (`08-overlapping-gemm-reduce-scatter.py`): persistent GEMM
  producer (`kernel_gemm_rs_producer_persistent`) overlapped with
  `reduce_scatter_2d_op` via `gemm_rs_multi_node`.

Every installed pinned source file is verified against its SHA-256 digest before
any kernel executes. Nothing of the pinned checkout is modified.
"""
from contextlib import ExitStack
from hashlib import sha256
import importlib.util
import os
from pathlib import Path
import sys

T04_FILE = '04-deepseek-infer-all2all.py'
T04_SHA256 = '8b644b8256ff5c669c6b30d56b21f6eed6edab424fd28ea0b7a67d725ccd2b6e'
T08_FILE = '08-overlapping-gemm-reduce-scatter.py'
T08_SHA256 = 'a15ec72d117d409cbd7f08c00604eecac8e17e047e80949eb0b48121d53334cb'
RS_SHA256 = '3704556b50fe5341945b02b1ff28735fdea13e15f08c53f45d647ae9b89ee423'


def checked(path, digest, label):
    """Verify the pinned source file's SHA-256 before loading or executing it."""
    path = Path(path)
    actual = sha256(path.read_bytes()).hexdigest()
    if actual != digest:
        raise ValueError(f'installed {label} differs from Triton-distributed 7908e4ea '
                         f'(expected {digest}, got {actual})')
    return path


def tutorial_path(filename):
    """Locate `tutorials/<filename>` beside the editable install of `triton_dist`."""
    from gpurun import dist
    launcher = dist.launch_script()
    if launcher is None:
        raise ValueError('scripts/launch.sh not found beside an editable install of triton_dist')
    return launcher.parents[1] / 'tutorials' / filename


def import_tutorial(path, module_name):
    """Import a tutorial with an `if __name__ == "__main__":` guard without running main."""
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ValueError(f'could not create module spec for {path}')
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
    print(f'tutorial-04-08 rank {seen[0]}/{seen[1]}: LOCAL_WORLD_SIZE={local} '
          f'nodes={seen[3]} LOCAL_RANK={local_rank} device={device}', flush=True)
    return world, local


def run_tutorial04(rank, ranks, inputs, outputs, launch):
    """Run pinned Tutorial 04 BF16 dispatch/combine round-trip on two GPUs."""
    if ranks != 2 or rank not in (0, 1):
        raise ValueError(f'tutorial 04 batch expects ranks=2, got rank={rank}, ranks={ranks}')
    m = int(launch['M'])
    n = int(launch['N'])
    g = int(launch['G'])
    topk = int(launch['topk'])
    rounds = int(launch['rounds'])
    online_quant = bool(launch.get('online_quant_fp8', False))
    if online_quant:
        raise ValueError('tutorial-04-08 runs Tutorial 04 in default BF16 mode (online_quant_fp8=False)')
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

    path = checked(tutorial_path(T04_FILE), T04_SHA256, 'tutorial 04')
    mod = import_tutorial(path, 'veritile_t04_pinned')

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


def run_tutorial08(rank, ranks, inputs, outputs, launch):
    """Run pinned Tutorial 08 GEMM + reduce-scatter on two GPUs."""
    if ranks != 2 or rank not in (0, 1):
        raise ValueError(f'tutorial 08 batch expects ranks=2, got rank={rank}, ranks={ranks}')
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

    import torch
    from triton_dist import nv_utils
    import triton_dist.kernels.nvidia.reduce_scatter as rs
    from triton_dist.utils import (
        finalize_distributed,
        initialize_distributed,
        nvshmem_barrier_all_on_stream,
    )

    path = checked(tutorial_path(T08_FILE), T08_SHA256, 'tutorial 08')
    checked(Path(rs.__file__), RS_SHA256, 'reduce_scatter.py')
    mod = import_tutorial(path, 'veritile_t08_pinned')

    group = initialize_distributed()
    try:
        if (group.rank(), group.size()) != (rank, ranks):
            raise ValueError('T08 runtime rank/world disagrees with launcher')
        _, local = record_topology(torch, group, outputs)
        print(f'tutorial-04-08 T08 rank {rank}: has_fullmesh_nvlink()={nv_utils.has_fullmesh_nvlink()}', flush=True)

        a_logical = inputs['A'][rank]
        b_logical = inputs['B'][rank]
        if a_logical.shape[0] * row_repeat != m or b_logical.shape[0] * col_repeat != n:
            raise ValueError(f'T08 band expansion mismatch: A={a_logical.shape}, B={b_logical.shape}')
        if a_logical.shape[1] != k_local or b_logical.shape[1] != k_local:
            raise ValueError(f'T08 K_local mismatch: expected {k_local}')

        a = a_logical.repeat_interleave(row_repeat, dim=0).contiguous()
        b = b_logical.repeat_interleave(col_repeat, dim=0).contiguous()

        rs_stream = torch.cuda.Stream(priority=-1)
        ctx = mod.create_gemm_rs_context(
            m, n, rank, ranks, local, torch.bfloat16, rs_stream,
            BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k, GROUP_M=group_m, stages=stages,
        )
        try:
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


def run(rank, ranks, inputs, outputs, launch):
    """Per-rank gpurun entrypoint dispatching Tutorial 04 and Tutorial 08 tests."""
    tutorial = launch.get('tutorial')
    if tutorial == '04':
        return run_tutorial04(rank, ranks, inputs, outputs, launch)
    if tutorial == '08':
        return run_tutorial08(rank, ranks, inputs, outputs, launch)
    raise ValueError(f'unsupported tutorial selector {tutorial!r}; expected "04" or "08"')
