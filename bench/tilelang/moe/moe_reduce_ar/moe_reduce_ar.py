"""TileScale MoE reduce + all-reduce implementation (K-M.22 / #287).

Authored for VeriTile against the pinned TileScale API
(tile-ai/tilescale@71e71457d40ed6e6a2dad297936bfdbff21d104b, inventoried in
bench/tilelang/overlap/SOURCES.md and documents/dist/TileScaleSubset.md; there is
no upstream TileScale moe_reduce_ar source, this kernel does not run at the
DeepEP v1 pin 9ba8a605 where T.wait_eq lacks scope/semantics keywords, and
deepep_v1_calls_read_by_main_rows does not cover these calls),
mirroring the repaired Triton-distributed D5 moe_reduce_ar protocol
(bench/dist/moe/moe_reduce_ar/moe_reduce_ar_fixed.py).

Key protocol properties carried over from repaired D5:
1. Producer grouped-GEMM last-arriver counter uses GPU-scope `acq_rel`
   (`T.atom_add(..., scope="gpu", sem="acq_rel")`) before GPU-scope `release`
   publication of `gemm_done_flag[group_id]` and GPU-scope `relaxed` counter
   reset to 0.
2. Host orchestration clears `gemm_counter`, `gemm_done_flag`, and
   `topk_done_flag` and runs a barrier BEFORE
   `ctx.reduce_stream.wait_stream(current_stream)` so context reuse cannot
   observe a stale 1 from a previous invocation.
3. Consumer top-k reduction + cross-rank all-reduce (1 CTA per rank,
   `with T.Kernel(1, threads=threads)`):
   - Waits GPU-scope `acquire` on local `gemm_done_flag[n_chunk] == 1`.
   - Sums `TOPK` expert slots per token in explicit ascending slot order
     (`for k in T.serial(TOPK):`) into local symmetric `symm_reduce_buffer`.
   - Synchronizes cross-rank readiness with explicit system-scope
     `T.st(topk_done_flag[peer, rank], 1, scope="sys", sem="release", dst_pe=peer)`
     and `T.wait_eq(topk_done_flag[rank, src_rank], 1, scope="sys", semantics="acquire")`
     (avoiding `T.barrier_blocks` exit acquire, E-TS19, and avoiding D5's
     multi-CTA pre-publish grid-barrier race by design).
   - Pulls every rank's `symm_reduce_buffer` tile via `T.get_block` and sums
     across ranks in explicit ascending rank order (`for src_rank in T.serial(num_ranks):`)
     into local symmetric `symm_output_buffer`.

No GPU runtime is required to parse or AST-scan this file; `moe_reduce_ar_python_ref`
provides a dependency-free pure-Python reference for the two-rank concrete fixture.
"""

from dataclasses import dataclass, field
from typing import List, Sequence

try:
    import torch
except ImportError:  # pragma: no cover - allow AST/reference checks without torch
    torch = None  # type: ignore[assignment]

try:
    import tilelang
    import tilelang.language as T
except ImportError:  # pragma: no cover - allow AST/reference checks without tilelang
    tilelang = None  # type: ignore[assignment]
    T = None  # type: ignore[assignment]


@dataclass
class MoEReduceARContext:
    """Pre-allocated symmetric and local synchronization state for TileScale MoE AR."""

    max_M: int
    N: int
    num_experts: int
    topk: int
    dtype: object
    rank: int
    num_ranks: int
    num_local_ranks: int
    n_chunks_max: int
    gemm_counter: object
    gemm_done_flag: object
    topk_done_flag: object
    symm_reduce_buffer: object
    symm_output_buffer: object
    reduce_stream: object = field(default=None)


def create_moe_ar_context(
    rank: int,
    world_size: int,
    local_world_size: int,
    max_token_num: int,
    hidden_dim: int,
    num_experts: int,
    topk: int,
    input_dtype,
    allocator,
    n_chunks_max: int = 8,
) -> MoEReduceARContext:
    """Create local and symmetric buffers for TileScale MoE reduce + all-reduce."""
    assert max_token_num % topk == 0, "max_token_num must be divisible by topk"
    device = torch.cuda.current_device()
    ntokens = max_token_num // topk
    gemm_counter = torch.zeros((n_chunks_max,), dtype=torch.uint32, device=device)
    gemm_done_flag = torch.zeros((n_chunks_max,), dtype=torch.int32, device=device)
    topk_done_flag = allocator.alloc_symm((world_size, world_size), dtype=torch.int32)
    topk_done_flag.zero_()
    symm_reduce_buffer = allocator.alloc_symm((ntokens, hidden_dim), dtype=input_dtype)
    symm_reduce_buffer.zero_()
    symm_output_buffer = allocator.alloc_symm((ntokens, hidden_dim), dtype=input_dtype)
    symm_output_buffer.zero_()
    reduce_stream = torch.cuda.Stream(priority=-1)
    torch.distributed.barrier()
    torch.cuda.synchronize()
    return MoEReduceARContext(
        max_M=max_token_num,
        N=hidden_dim,
        num_experts=num_experts,
        topk=topk,
        dtype=input_dtype,
        rank=rank,
        num_ranks=world_size,
        num_local_ranks=local_world_size,
        n_chunks_max=n_chunks_max,
        gemm_counter=gemm_counter,
        gemm_done_flag=gemm_done_flag,
        topk_done_flag=topk_done_flag,
        symm_reduce_buffer=symm_reduce_buffer,
        symm_output_buffer=symm_output_buffer,
        reduce_stream=reduce_stream,
    )


def moe_gather_ar_grouped_gemm_kernel(
    M: int,
    N: int,
    K: int,
    E: int,
    N_CHUNKS: int,
    BLOCK_M: int = 64,
    BLOCK_N: int = 64,
    BLOCK_K: int = 32,
    dtype: str = "bfloat16",
    accum_dtype: str = "float32",
    threads: int = 128,
):
    """TileScale grouped-GEMM producer with repaired GPU acq_rel chunk publication."""
    num_block_m = T.ceildiv(M, BLOCK_M)
    num_block_n = T.ceildiv(N, BLOCK_N)
    group_size_n = T.ceildiv(num_block_n, N_CHUNKS)
    total_blocks = num_block_m * num_block_n

    # Return PrimFunc directly for tilelang.compile (inner @tilelang.jit rejects PrimFunc).
    @T.prim_func
    def main(
        A: T.Tensor((M, K), dtype),
        B: T.Tensor((E, K, N), dtype),
        C: T.Tensor((M, N), dtype),
        gather_index: T.Tensor((M,), "int32"),
        expert_index: T.Tensor((num_block_m,), "int32"),
        gemm_counter: T.Tensor((N_CHUNKS,), "uint32"),
        gemm_done_flag: T.Tensor((N_CHUNKS,), "int32"),
    ):
        with T.Kernel(total_blocks, threads=threads) as pid:
            nblocks_per_group = group_size_n * num_block_m
            group_id = pid // nblocks_per_group
            remainder = pid - group_id * nblocks_per_group
            pid_m = remainder // group_size_n
            pid_n = remainder % group_size_n + group_id * group_size_n
            tiles_n_this_group = T.min(group_size_n, num_block_n - group_id * group_size_n)
            tiles_per_group = num_block_m * tiles_n_this_group

            A_shared = T.alloc_shared((BLOCK_M, BLOCK_K), dtype)
            B_shared = T.alloc_shared((BLOCK_K, BLOCK_N), dtype)
            C_local = T.alloc_fragment((BLOCK_M, BLOCK_N), accum_dtype)
            C_shared = T.alloc_shared((BLOCK_M, BLOCK_N), dtype)

            expert_id = expert_index[pid_m]
            T.clear(C_local)
            for ko in T.Pipelined(T.ceildiv(K, BLOCK_K), num_stages=2):
                for i, k in T.Parallel(BLOCK_M, BLOCK_K):
                    # Inline gather_index lookup (avoid tirx.Bind inside T.Pipelined).
                    A_shared[i, k] = A[gather_index[pid_m * BLOCK_M + i], ko * BLOCK_K + k]
                T.copy(
                    B[expert_id, ko * BLOCK_K : (ko + 1) * BLOCK_K, pid_n * BLOCK_N : (pid_n + 1) * BLOCK_N],
                    B_shared,
                )
                T.gemm(A_shared, B_shared, C_local)

            T.copy(C_local, C_shared)
            for i, j in T.Parallel(BLOCK_M, BLOCK_N):
                # Inline gather_index lookup (avoid tirx.Bind inside T.Parallel).
                C[gather_index[pid_m * BLOCK_M + i], pid_n * BLOCK_N + j] = C_shared[i, j]

            T.sync_threads()
            tx = T.get_thread_binding(0)
            if tx == 0:
                old_cnt = T.atom_add(
                    gemm_counter[group_id],
                    1,
                    scope="gpu",
                    sem="acq_rel",
                )
                if T.cast(old_cnt, "int32") == tiles_per_group - 1:
                    T.st(
                        gemm_done_flag[group_id],
                        1,
                        scope="gpu",
                        sem="release",
                    )
                    T.st(
                        gemm_counter[group_id],
                        0,
                        scope="gpu",
                        sem="relaxed",
                    )

    return main


def reduce_topk_allreduce_kernel(
    ntokens: int,
    N: int,
    WORLD_SIZE: int,
    N_CHUNKS: int,
    TOPK: int,
    BLOCK_M: int = 1,
    BLOCK_N: int = 2,
    dtype: str = "bfloat16",
    accum_dtype: str = "float32",
    threads: int = 32,
):
    """TileScale MoE top-k reduction + cross-rank all-reduce kernel.

    Each rank (1 CTA per rank):
    1. Waits GPU-acquire on its local `gemm_done_flag[n_chunk] == 1`.
    2. Sums `TOPK` expert slots per token in explicit ascending slot order
       `0, 1, ..., TOPK - 1` into local symmetric `symm_reduce_buffer`.
    3. Publishes system-scope release `topk_done_flag[peer, rank] = 1` to every
       peer (`dst_pe=peer`) and waits system-scope acquire on local
       `topk_done_flag[rank, src_rank] == 1` for every peer.
    4. Pulls each rank's `symm_reduce_buffer` tile via `T.get_block` and sums in
       explicit ascending rank order `0, 1, ..., WORLD_SIZE - 1` into local
       symmetric `symm_output_buffer`.
    """
    n_per_chunk = N // N_CHUNKS

    # Return PrimFunc directly for tilelang.compile (inner @tilelang.jit rejects PrimFunc).
    @T.prim_func
    def main(
        grouped_gemm_out: T.Tensor((ntokens * TOPK, N), dtype),
        symm_reduce_buffer: T.Tensor((ntokens, N), dtype),
        symm_output_buffer: T.Tensor((ntokens, N), dtype),
        gemm_done_flag: T.Tensor((N_CHUNKS,), "int32"),
        topk_done_flag: T.Tensor((WORLD_SIZE, WORLD_SIZE), "int32"),
    ):
        with T.Kernel(1, threads=threads) as pid:
            rank = T.get_rank()
            num_ranks = T.get_num_ranks()
            tx = T.get_thread_binding(0)

            local_acc = T.alloc_fragment((BLOCK_M, BLOCK_N), accum_dtype)
            local_stage = T.alloc_shared((BLOCK_M, BLOCK_N), dtype)
            peer_stage = T.alloc_shared((BLOCK_M, BLOCK_N), dtype)
            final_acc = T.alloc_fragment((BLOCK_M, BLOCK_N), accum_dtype)
            final_stage = T.alloc_shared((BLOCK_M, BLOCK_N), dtype)

            # Phase 1: Wait for each GEMM chunk and reduce TOPK slots into local symm_reduce_buffer.
            for n_chunk in T.serial(N_CHUNKS):
                if tx == 0:
                    T.wait_eq(
                        gemm_done_flag[n_chunk],
                        1,
                        scope="gpu",
                        semantics="acquire",
                    )
                T.sync_threads()

                col_base = n_chunk * n_per_chunk
                for m_tile in T.serial(T.ceildiv(ntokens, BLOCK_M)):
                    for n_tile in T.serial(T.ceildiv(n_per_chunk, BLOCK_N)):
                        T.clear(local_acc)
                        for k in T.serial(TOPK):
                            for i, j in T.Parallel(BLOCK_M, BLOCK_N):
                                tok = m_tile * BLOCK_M + i
                                col = col_base + n_tile * BLOCK_N + j
                                local_acc[i, j] = local_acc[i, j] + T.cast(
                                    grouped_gemm_out[tok * TOPK + k, col],
                                    accum_dtype,
                                )
                        T.copy(local_acc, local_stage)
                        for i, j in T.Parallel(BLOCK_M, BLOCK_N):
                            symm_reduce_buffer[
                                m_tile * BLOCK_M + i,
                                col_base + n_tile * BLOCK_N + j,
                            ] = local_stage[i, j]

            # Phase 2: Explicit cross-rank system-scope release/acquire handshake on topk_done_flag.
            T.sync_threads()
            if tx == 0:
                for peer in T.serial(num_ranks):
                    if peer != rank:
                        T.st(
                            topk_done_flag[peer, rank],
                            1,
                            scope="sys",
                            sem="release",
                            dst_pe=peer,
                        )
                for src_rank in T.serial(num_ranks):
                    if src_rank != rank:
                        T.wait_eq(
                            topk_done_flag[rank, src_rank],
                            1,
                            scope="sys",
                            semantics="acquire",
                        )
            T.sync_threads()

            # Phase 3: Pull every rank's symm_reduce_buffer via T.get_block and all-reduce in rank order.
            for n_chunk in T.serial(N_CHUNKS):
                col_base = n_chunk * n_per_chunk
                for m_tile in T.serial(T.ceildiv(ntokens, BLOCK_M)):
                    for n_tile in T.serial(T.ceildiv(n_per_chunk, BLOCK_N)):
                        T.clear(final_acc)
                        for src_rank in T.serial(num_ranks):
                            T.sync_threads()
                            T.get_block(
                                T.address_of(
                                    symm_reduce_buffer[
                                        m_tile * BLOCK_M,
                                        col_base + n_tile * BLOCK_N,
                                    ]
                                ),
                                T.address_of(peer_stage[0, 0]),
                                BLOCK_M * BLOCK_N,
                                src_rank,
                            )
                            T.sync_threads()
                            for i, j in T.Parallel(BLOCK_M, BLOCK_N):
                                final_acc[i, j] = final_acc[i, j] + T.cast(
                                    peer_stage[i, j],
                                    accum_dtype,
                                )
                        T.copy(final_acc, final_stage)
                        for i, j in T.Parallel(BLOCK_M, BLOCK_N):
                            symm_output_buffer[
                                m_tile * BLOCK_M + i,
                                col_base + n_tile * BLOCK_N + j,
                            ] = final_stage[i, j]

    return main


def run_moe_reduce_ar_tilescale(
    x,
    weights,
    gather_index,
    expert_index,
    ctx: MoEReduceARContext,
    n_chunks: int = 1,
    block_m: int = 64,
    block_n: int = 64,
    block_k: int = 32,
):
    """Host launcher for TileScale MoE reduce + all-reduce.

    Preserves the repaired D5 host reset order: `gemm_counter`, `gemm_done_flag`,
    and `topk_done_flag` are zeroed and barriered BEFORE `ctx.reduce_stream.wait_stream`.
    """
    M, K = x.shape
    N = weights.shape[-1]
    assert M <= ctx.max_M and M % ctx.topk == 0
    assert N == ctx.N and N % n_chunks == 0
    ntokens = M // ctx.topk

    current_stream = torch.cuda.current_stream()
    # Repaired D5 reset order: zero counters/flags BEFORE barrier and stream join.
    ctx.gemm_counter.zero_()
    ctx.gemm_done_flag.zero_()
    ctx.topk_done_flag.zero_()
    torch.distributed.barrier()
    ctx.reduce_stream.wait_stream(current_stream)

    grouped_gemm_out = torch.empty((M, N), dtype=ctx.dtype, device=x.device)

    prod_kernel = moe_gather_ar_grouped_gemm_kernel(
        M, N, K, ctx.num_experts, n_chunks, block_m, block_n, block_k
    )
    prod_kernel(
        x,
        weights,
        grouped_gemm_out,
        gather_index,
        expert_index,
        ctx.gemm_counter,
        ctx.gemm_done_flag,
    )

    with torch.cuda.stream(ctx.reduce_stream):
        cons_kernel = reduce_topk_allreduce_kernel(
            ntokens=ntokens,
            N=N,
            WORLD_SIZE=ctx.num_ranks,
            N_CHUNKS=n_chunks,
            TOPK=ctx.topk,
            BLOCK_M=1,
            BLOCK_N=N // n_chunks,
        )
        cons_kernel(
            grouped_gemm_out,
            ctx.symm_reduce_buffer,
            ctx.symm_output_buffer,
            ctx.gemm_done_flag,
            ctx.topk_done_flag,
        )

    current_stream.wait_stream(ctx.reduce_stream)
    return ctx.symm_output_buffer[:ntokens]


def run_moe_reduce_ar_reference(grouped_gemm_out, topk: int):
    """Sequential PyTorch post-GEMM reference matching D5 run_moe_reduce_ar_triton_non_overlap."""
    M, N = grouped_gemm_out.shape
    ntokens = M // topk
    out_reduce_topk = torch.sum(grouped_gemm_out.reshape(ntokens, topk, N), dim=1, keepdim=False)
    torch.distributed.all_reduce(out_reduce_topk)
    return out_reduce_topk


# Concrete two-rank fixture shared with the Lean two-rank interpreter witness
# (`bench/tilelang/moe/moe_reduce_ar/Kernels.lean`, `Check.lean`, and
# `bench/equiv/moe_reduce_ar/Check.lean`).
# Layout: [rank][slot][col], shape (2, 2, 2) for 1 token, 2 expert slots, 2 columns.
# All inputs, top-k subtotals, and all-reduce outputs are small positive
# integers exact in BF16, FP16, FP32, and Nat.
TWO_RANK_AR_FIXTURE: List[List[List[int]]] = [
    # Rank 0: slot 0 = [1, 2], slot 1 = [3, 5] -> local subtotal = [4, 7]
    [[1, 2], [3, 5]],
    # Rank 1: slot 0 = [7, 11], slot 1 = [2, 1] -> local subtotal = [9, 12]
    [[7, 11], [2, 1]],
]

TWO_RANK_AR_EXPECTED: List[List[int]] = [
    [13, 19],  # Rank 0 all-reduce output: [4 + 9, 7 + 12]
    [13, 19],  # Rank 1 all-reduce output: [4 + 9, 7 + 12]
]


def moe_reduce_ar_python_ref(
    per_rank_gemm_out: Sequence[Sequence[Sequence[int]]],
) -> List[List[int]]:
    """Dependency-free pure-Python reference for post-GEMM MoE top-k reduce + all-reduce.

    `per_rank_gemm_out[r][slot][col]` gives rank `r`'s post-GEMM output for
    1 token, expert slot `slot`, and hidden column `col`, evaluated in explicit
    ascending slot order (`0 .. topk - 1`) then ascending rank order (`0 .. world_size - 1`).
    """
    world_size = len(per_rank_gemm_out)
    assert world_size > 0
    topk = len(per_rank_gemm_out[0])
    cols = len(per_rank_gemm_out[0][0])

    # Step 1: local top-k reduction into symm_reduce_buffer[r][col] (ascending slot order)
    symm_reduce = [[0 for _ in range(cols)] for _ in range(world_size)]
    for r in range(world_size):
        for c in range(cols):
            acc = 0
            for k in range(topk):
                acc += per_rank_gemm_out[r][k][c]
            symm_reduce[r][c] = acc

    # Step 2: per-rank cross-rank all-reduce into symm_output_buffer[dst][col] (ascending rank order)
    out = [[0 for _ in range(cols)] for _ in range(world_size)]
    for dst in range(world_size):
        for c in range(cols):
            acc = 0
            for src in range(world_size):
                acc += symm_reduce[src][c]
            out[dst][c] = acc
    return out
