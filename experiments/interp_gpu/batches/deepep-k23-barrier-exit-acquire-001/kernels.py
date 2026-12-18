"""TileScale K23-shaped GPU kernels for DeepEP `T.barrier_blocks` exit acquire (Issue #2164).

Models the in-kernel K23 `notify_dispatch_main` (`DD:37-120`, specifically the
`DD:70` `T.barrier_blocks` handoff) directly on the pinned TileScale `9ba8a605`
`tl::barrier_blocks` CUDA template (`src/tl_templates/cuda/sync.h:156-185`):

- **Exact K23 CTA geometry (zero helper CTAs beyond K23 itself):**
  Launches `num_ctas = num_ranks + 1 = 3` blocks of `threads = 128` (4 warps),
  matching `DD:30, 55`.
- **Block 0 (`bx == 0`, `DD:59-99`):**
  1. `DD:61`: `T.sync_blocks(start_barrier)` (`tl::barrier_blocks<false>`).
  2. `DD:65-68`: threads `tx < 2` issue default weak global peer/self stores
     `T.st(per_rank_buffer[rank, tx], ..., dst_pe=tx)` and
     `T.st(per_expert_buffer[rank, e], ..., dst_pe=tx)` for `e in 0..num_local_experts-1`.
  3. `DD:70`: `T.barrier_blocks(handoff_barrier)` (`tl::barrier_blocks<true>`,
     entry `memory_fence_sys()`, `atomicAdd_system`/`atomicSub_system`,
     `ld_volatile_global` spin, `__syncthreads()`, no exit acquire fence in
     `k23_plain_exit`; followed by `T.fence_sys()` + `T.sync_threads()` in
     `k23_acquire_exit_control`; replaced by `T.sync_blocks(handoff_barrier)`
     in `k23_sync_blocks_control`).
  4. `DD:73-86`: plain global loads of `per_rank_buffer[0..1, rank]` (by
     `tx == rank`) and `per_expert_buffer[0..1, tx]` (by `tx < num_local_experts`),
     recording raw observed values and computing K23's rank prefix sum and
     per-expert sums.
  5. `DD:87`: `T.sync_threads()`.
  6. `DD:94-97`: clears the 4 channel metadata arrays (`channel_meta`).
  7. `DD:99`: `T.barrier_blocks(end_barrier)` + `T.fence_sys()` + `T.sync_threads()`
     as the trial-boundary isolation barrier so trial `t`'s post-`DD:70` reads
     strictly precede trial `t + 1`'s overwrites, isolating `DD:70` as the sole
     barrier without an exit acquire fence.
- **Blocks `bx in {1, 2}` (`DD:100-118`):**
  Compute per-channel counts from `is_token_in_rank` and the inclusive prefix
  sum in `channel_prefix_matrix` with `T.sync_threads()` (`DD:114`). Strictly
  disjoint from `per_rank_buffer`, `per_expert_buffer`, and all barrier tensors;
  no L1-warming helper CTAs exist in this batch.

Three explicit `@T.prim_func` factories (zero parse-time branch ambiguity):
1. `build_k23_plain_exit`
2. `build_k23_acquire_exit_control`
3. `build_k23_sync_blocks_control`

This module performs no top-level `tilelang` or `torch` imports so CPU-only
tests can inspect its AST and verify lowered CUDA invariants without GPU packages.
Empirical observations only; class 甲 (`undocumented reliance`) remains in effect
unless the coordinator records otherwise from the judged result.
"""
import re

_BARRIER_BLOCKS_RE = re.compile(r"\btl::barrier_blocks\s*\(")
_SYNC_BLOCKS_RE = re.compile(r"\btl::barrier_blocks\s*<\s*false\s*>\s*\(")
_FENCE_SYS_RE = re.compile(r"\btl::memory_fence_sys\s*\(")
_TL_ST_RE = re.compile(r"\btl::st\s*<")
_SYNCTHREADS_RE = re.compile(r"\b__syncthreads\s*\(\s*\)")
_KERNEL_SYMBOL_RE = re.compile(r"\b(__global__\s+void(?:\s+__launch_bounds__\([^)]*\))?\s+)[A-Za-z_][A-Za-z0-9_]*")


def build_k23_plain_exit(
    T,
    n_trials,
    num_local_experts,
    num_channels,
    tokens_per_channel,
    threads,
    num_ctas,
):
    """K23-shaped `DD:70` handoff: `T.barrier_blocks` with plain exit (no exit acquire fence)."""
    slots_per_trial = 1 + num_local_experts
    meta_words = num_channels * 2
    num_tokens = num_channels * tokens_per_channel

    @T.prim_func
    def k23_plain_exit(
        rank: T.int32,
        write_tag: T.int32,
        per_rank_buffer: T.Tensor((2, 2), "int32"),
        per_expert_buffer: T.Tensor((2, num_local_experts), "int32"),
        start_barrier: T.Tensor((2,), "int32"),
        handoff_barrier: T.Tensor((2,), "int32"),
        end_barrier: T.Tensor((2,), "int32"),
        captured_rank: T.Tensor((n_trials, 2), "int32"),
        captured_expert: T.Tensor((n_trials, 2 * num_local_experts), "int32"),
        rank_prefix_sink: T.Tensor((1,), "int32"),
        expert_sum_sink: T.Tensor((num_local_experts,), "int32"),
        channel_meta: T.Tensor((4, meta_words), "int32"),
        is_token_in_rank: T.Tensor((num_tokens, 2), "int32"),
        channel_prefix_matrix: T.Tensor((2, num_channels), "int32"),
    ):
        with T.Kernel(num_ctas, threads=threads) as bx:
            tx = T.get_thread_binding()

            if bx == 0:
                for trial in T.serial(n_trials):
                    T.sync_blocks(start_barrier)

                    if tx < 2:
                        val_r = T.alloc_var("int32")
                        val_r = write_tag + trial * slots_per_trial
                        T.st(per_rank_buffer[rank, tx], val_r, dst_pe=tx)
                        for e in T.serial(num_local_experts):
                            val_e = T.alloc_var("int32")
                            val_e = write_tag + trial * slots_per_trial + 1 + e
                            T.st(per_expert_buffer[rank, e], val_e, dst_pe=tx)

                    T.barrier_blocks(handoff_barrier)

                    if tx == rank:
                        r0 = T.alloc_var("int32")
                        r1 = T.alloc_var("int32")
                        r0 = per_rank_buffer[0, tx]
                        r1 = per_rank_buffer[1, tx]
                        captured_rank[trial, 0] = r0
                        captured_rank[trial, 1] = r1
                        rank_prefix_sink[0] = r0 + r1

                    if tx < num_local_experts:
                        e0 = T.alloc_var("int32")
                        e1 = T.alloc_var("int32")
                        e0 = per_expert_buffer[0, tx]
                        e1 = per_expert_buffer[1, tx]
                        captured_expert[trial, tx] = e0
                        captured_expert[trial, num_local_experts + tx] = e1
                        expert_sum_sink[tx] = e0 + e1

                    T.sync_threads()

                    if tx < meta_words:
                        channel_meta[0, tx] = 0
                        channel_meta[1, tx] = 0
                        channel_meta[2, tx] = 0
                        channel_meta[3, tx] = 0

                    T.barrier_blocks(end_barrier)
                    T.fence_sys()
                    T.sync_threads()
            else:
                dst_r = bx - 1
                for trial in T.serial(n_trials):
                    if tx < num_channels:
                        cnt = T.alloc_var("int32")
                        cnt = 0
                        base_tok = tx * tokens_per_channel
                        for k in T.serial(tokens_per_channel):
                            cnt = cnt + is_token_in_rank[base_tok + k, dst_r]
                        channel_prefix_matrix[dst_r, tx] = cnt
                    T.sync_threads()
                    if tx == 0:
                        acc = T.alloc_var("int32")
                        acc = 0
                        for c in T.serial(num_channels):
                            acc = acc + channel_prefix_matrix[dst_r, c]
                            channel_prefix_matrix[dst_r, c] = acc
                    T.sync_threads()

    return k23_plain_exit


def build_k23_acquire_exit_control(
    T,
    n_trials,
    num_local_experts,
    num_channels,
    tokens_per_channel,
    threads,
    num_ctas,
):
    """K23-shaped strong control: identical to plain-exit plus `T.fence_sys()` + `T.sync_threads()` after `DD:70`."""
    slots_per_trial = 1 + num_local_experts
    meta_words = num_channels * 2
    num_tokens = num_channels * tokens_per_channel

    @T.prim_func
    def k23_acquire_exit_control(
        rank: T.int32,
        write_tag: T.int32,
        per_rank_buffer: T.Tensor((2, 2), "int32"),
        per_expert_buffer: T.Tensor((2, num_local_experts), "int32"),
        start_barrier: T.Tensor((2,), "int32"),
        handoff_barrier: T.Tensor((2,), "int32"),
        end_barrier: T.Tensor((2,), "int32"),
        captured_rank: T.Tensor((n_trials, 2), "int32"),
        captured_expert: T.Tensor((n_trials, 2 * num_local_experts), "int32"),
        rank_prefix_sink: T.Tensor((1,), "int32"),
        expert_sum_sink: T.Tensor((num_local_experts,), "int32"),
        channel_meta: T.Tensor((4, meta_words), "int32"),
        is_token_in_rank: T.Tensor((num_tokens, 2), "int32"),
        channel_prefix_matrix: T.Tensor((2, num_channels), "int32"),
    ):
        with T.Kernel(num_ctas, threads=threads) as bx:
            tx = T.get_thread_binding()

            if bx == 0:
                for trial in T.serial(n_trials):
                    T.sync_blocks(start_barrier)

                    if tx < 2:
                        val_r = T.alloc_var("int32")
                        val_r = write_tag + trial * slots_per_trial
                        T.st(per_rank_buffer[rank, tx], val_r, dst_pe=tx)
                        for e in T.serial(num_local_experts):
                            val_e = T.alloc_var("int32")
                            val_e = write_tag + trial * slots_per_trial + 1 + e
                            T.st(per_expert_buffer[rank, e], val_e, dst_pe=tx)

                    T.barrier_blocks(handoff_barrier)
                    T.fence_sys()
                    T.sync_threads()

                    if tx == rank:
                        r0 = T.alloc_var("int32")
                        r1 = T.alloc_var("int32")
                        r0 = per_rank_buffer[0, tx]
                        r1 = per_rank_buffer[1, tx]
                        captured_rank[trial, 0] = r0
                        captured_rank[trial, 1] = r1
                        rank_prefix_sink[0] = r0 + r1

                    if tx < num_local_experts:
                        e0 = T.alloc_var("int32")
                        e1 = T.alloc_var("int32")
                        e0 = per_expert_buffer[0, tx]
                        e1 = per_expert_buffer[1, tx]
                        captured_expert[trial, tx] = e0
                        captured_expert[trial, num_local_experts + tx] = e1
                        expert_sum_sink[tx] = e0 + e1

                    T.sync_threads()

                    if tx < meta_words:
                        channel_meta[0, tx] = 0
                        channel_meta[1, tx] = 0
                        channel_meta[2, tx] = 0
                        channel_meta[3, tx] = 0

                    T.barrier_blocks(end_barrier)
                    T.fence_sys()
                    T.sync_threads()
            else:
                dst_r = bx - 1
                for trial in T.serial(n_trials):
                    if tx < num_channels:
                        cnt = T.alloc_var("int32")
                        cnt = 0
                        base_tok = tx * tokens_per_channel
                        for k in T.serial(tokens_per_channel):
                            cnt = cnt + is_token_in_rank[base_tok + k, dst_r]
                        channel_prefix_matrix[dst_r, tx] = cnt
                    T.sync_threads()
                    if tx == 0:
                        acc = T.alloc_var("int32")
                        acc = 0
                        for c in T.serial(num_channels):
                            acc = acc + channel_prefix_matrix[dst_r, c]
                            channel_prefix_matrix[dst_r, c] = acc
                    T.sync_threads()

    return k23_acquire_exit_control


def build_k23_sync_blocks_control(
    T,
    n_trials,
    num_local_experts,
    num_channels,
    tokens_per_channel,
    threads,
    num_ctas,
):
    """K23-shaped 3-CTA sensitivity control: replaces `DD:70` `T.barrier_blocks` with `T.sync_blocks`."""
    slots_per_trial = 1 + num_local_experts
    meta_words = num_channels * 2
    num_tokens = num_channels * tokens_per_channel

    @T.prim_func
    def k23_sync_blocks_control(
        rank: T.int32,
        write_tag: T.int32,
        per_rank_buffer: T.Tensor((2, 2), "int32"),
        per_expert_buffer: T.Tensor((2, num_local_experts), "int32"),
        start_barrier: T.Tensor((2,), "int32"),
        handoff_barrier: T.Tensor((2,), "int32"),
        end_barrier: T.Tensor((2,), "int32"),
        captured_rank: T.Tensor((n_trials, 2), "int32"),
        captured_expert: T.Tensor((n_trials, 2 * num_local_experts), "int32"),
        rank_prefix_sink: T.Tensor((1,), "int32"),
        expert_sum_sink: T.Tensor((num_local_experts,), "int32"),
        channel_meta: T.Tensor((4, meta_words), "int32"),
        is_token_in_rank: T.Tensor((num_tokens, 2), "int32"),
        channel_prefix_matrix: T.Tensor((2, num_channels), "int32"),
    ):
        with T.Kernel(num_ctas, threads=threads) as bx:
            tx = T.get_thread_binding()

            if bx == 0:
                for trial in T.serial(n_trials):
                    T.sync_blocks(start_barrier)

                    if tx < 2:
                        val_r = T.alloc_var("int32")
                        val_r = write_tag + trial * slots_per_trial
                        T.st(per_rank_buffer[rank, tx], val_r, dst_pe=tx)
                        for e in T.serial(num_local_experts):
                            val_e = T.alloc_var("int32")
                            val_e = write_tag + trial * slots_per_trial + 1 + e
                            T.st(per_expert_buffer[rank, e], val_e, dst_pe=tx)

                    T.sync_blocks(handoff_barrier)

                    if tx == rank:
                        r0 = T.alloc_var("int32")
                        r1 = T.alloc_var("int32")
                        r0 = per_rank_buffer[0, tx]
                        r1 = per_rank_buffer[1, tx]
                        captured_rank[trial, 0] = r0
                        captured_rank[trial, 1] = r1
                        rank_prefix_sink[0] = r0 + r1

                    if tx < num_local_experts:
                        e0 = T.alloc_var("int32")
                        e1 = T.alloc_var("int32")
                        e0 = per_expert_buffer[0, tx]
                        e1 = per_expert_buffer[1, tx]
                        captured_expert[trial, tx] = e0
                        captured_expert[trial, num_local_experts + tx] = e1
                        expert_sum_sink[tx] = e0 + e1

                    T.sync_threads()

                    if tx < meta_words:
                        channel_meta[0, tx] = 0
                        channel_meta[1, tx] = 0
                        channel_meta[2, tx] = 0
                        channel_meta[3, tx] = 0

                    T.barrier_blocks(end_barrier)
                    T.fence_sys()
                    T.sync_threads()
            else:
                dst_r = bx - 1
                for trial in T.serial(n_trials):
                    if tx < num_channels:
                        cnt = T.alloc_var("int32")
                        cnt = 0
                        base_tok = tx * tokens_per_channel
                        for k in T.serial(tokens_per_channel):
                            cnt = cnt + is_token_in_rank[base_tok + k, dst_r]
                        channel_prefix_matrix[dst_r, tx] = cnt
                    T.sync_threads()
                    if tx == 0:
                        acc = T.alloc_var("int32")
                        acc = 0
                        for c in T.serial(num_channels):
                            acc = acc + channel_prefix_matrix[dst_r, c]
                            channel_prefix_matrix[dst_r, c] = acc
                    T.sync_threads()

    return k23_sync_blocks_control


KERNEL_BUILDERS = {
    "k23_plain_exit": build_k23_plain_exit,
    "k23_acquire_exit_control": build_k23_acquire_exit_control,
    "k23_sync_blocks_control": build_k23_sync_blocks_control,
}


def verify_generated_cuda(variant, cuda_source):
    """Verify lowered TileScale CUDA emits the exact K23 barrier/fence/store sequence.

    Runs in memory after `tilelang.compile(...)`; no compiled artifacts are saved.
    """
    if not isinstance(cuda_source, str) or not cuda_source.strip():
        raise ValueError(f"empty lowered CUDA source for variant {variant!r}")
    if variant not in KERNEL_BUILDERS:
        raise ValueError(f"unsupported variant {variant!r}")

    bar_pos = [m.start() for m in _BARRIER_BLOCKS_RE.finditer(cuda_source)]
    sync_pos = [m.start() for m in _SYNC_BLOCKS_RE.finditer(cuda_source)]
    fence_pos = [m.start() for m in _FENCE_SYS_RE.finditer(cuda_source)]
    st_pos = [m.start() for m in _TL_ST_RE.finditer(cuda_source)]
    syncthreads_pos = [m.start() for m in _SYNCTHREADS_RE.finditer(cuda_source)]

    if variant == "k23_plain_exit":
        if len(bar_pos) != 2 or len(sync_pos) != 1 or len(fence_pos) != 1:
            raise ValueError(
                f"{variant}: expected 2 tl::barrier_blocks, 1 tl::barrier_blocks<false>, "
                f"and 1 tl::memory_fence_sys; got {len(bar_pos)}, {len(sync_pos)}, {len(fence_pos)}"
            )
        if not (sync_pos[0] < bar_pos[0] < bar_pos[1] < fence_pos[0]):
            raise ValueError(
                f"{variant}: expected start_sync_blocks < dd70_barrier_blocks < "
                f"dd99_barrier_blocks < end_fence_sys (no fence after dd70_barrier_blocks)"
            )
        if not any(sync_pos[0] < p < bar_pos[0] for p in st_pos):
            raise ValueError(f"{variant}: expected tl::st between start_barrier and dd70_barrier_blocks")
    elif variant == "k23_acquire_exit_control":
        if len(bar_pos) != 2 or len(sync_pos) != 1 or len(fence_pos) != 2:
            raise ValueError(
                f"{variant}: expected 2 tl::barrier_blocks, 1 tl::barrier_blocks<false>, "
                f"and 2 tl::memory_fence_sys; got {len(bar_pos)}, {len(sync_pos)}, {len(fence_pos)}"
            )
        if not (sync_pos[0] < bar_pos[0] < fence_pos[0] < bar_pos[1] < fence_pos[1]):
            raise ValueError(
                f"{variant}: expected start_sync_blocks < dd70_barrier_blocks < "
                f"dd70_exit_fence_sys < dd99_barrier_blocks < end_fence_sys"
            )
        if not any(sync_pos[0] < p < bar_pos[0] for p in st_pos):
            raise ValueError(f"{variant}: expected tl::st between start_barrier and dd70_barrier_blocks")
        if not any(fence_pos[0] < p < bar_pos[1] for p in syncthreads_pos):
            raise ValueError(
                f"{variant}: expected __syncthreads() after dd70_exit_fence_sys before dd99_barrier_blocks"
            )
    elif variant == "k23_sync_blocks_control":
        if len(bar_pos) != 1 or len(sync_pos) != 2 or len(fence_pos) != 1:
            raise ValueError(
                f"{variant}: expected 1 tl::barrier_blocks, 2 tl::barrier_blocks<false>, "
                f"and 1 tl::memory_fence_sys; got {len(bar_pos)}, {len(sync_pos)}, {len(fence_pos)}"
            )
        if not (sync_pos[0] < sync_pos[1] < bar_pos[0] < fence_pos[0]):
            raise ValueError(
                f"{variant}: expected start_sync_blocks < dd70_sync_blocks < "
                f"dd99_barrier_blocks < end_fence_sys"
            )
        if not any(sync_pos[0] < p < sync_pos[1] for p in st_pos):
            raise ValueError(f"{variant}: expected tl::st between start_barrier and dd70_sync_blocks")


def verify_generated_cuda_pair_diff(plain_cuda, control_cuda):
    """Verify lowered `k23_acquire_exit_control` differs from `k23_plain_exit` ONLY by the `DD:70` exit fence.

    Normalizes only the `__global__` kernel function symbol name and removes the
    first post-`DD:70` `tl::memory_fence_sys();` and its immediately following
    `__syncthreads();` from `control_cuda`, requiring exact line-by-line identity.
    """
    verify_generated_cuda("k23_plain_exit", plain_cuda)
    verify_generated_cuda("k23_acquire_exit_control", control_cuda)

    def _norm_lines(src):
        normalized = _KERNEL_SYMBOL_RE.sub(r"\1__k23_kernel__", src)
        return [line.strip() for line in normalized.splitlines() if line.strip()]

    plain_lines = _norm_lines(plain_cuda)
    ctrl_lines = _norm_lines(control_cuda)

    # Locate the DD:70 barrier line in control_cuda (first tl::barrier_blocks(...), not <false>).
    dd70_indices = [i for i, line in enumerate(ctrl_lines) if _BARRIER_BLOCKS_RE.search(line)]
    if len(dd70_indices) != 2:
        raise ValueError(f"expected 2 tl::barrier_blocks lines in control_cuda, got {len(dd70_indices)}")
    dd70_idx = dd70_indices[0]

    if dd70_idx + 2 >= len(ctrl_lines):
        raise ValueError("control_cuda truncated after dd70_barrier_blocks")
    if not _FENCE_SYS_RE.search(ctrl_lines[dd70_idx + 1]):
        raise ValueError(
            f"expected tl::memory_fence_sys() immediately after dd70_barrier_blocks, got {ctrl_lines[dd70_idx + 1]!r}"
        )
    if not _SYNCTHREADS_RE.search(ctrl_lines[dd70_idx + 2]):
        raise ValueError(
            f"expected __syncthreads() immediately after dd70_exit_fence_sys, got {ctrl_lines[dd70_idx + 2]!r}"
        )

    stripped_ctrl = ctrl_lines[: dd70_idx + 1] + ctrl_lines[dd70_idx + 3 :]
    if stripped_ctrl != plain_lines:
        raise ValueError(
            "lowered CUDA diff between k23_plain_exit and k23_acquire_exit_control "
            "contains changes outside the DD:70 exit tl::memory_fence_sys() + __syncthreads()"
        )
