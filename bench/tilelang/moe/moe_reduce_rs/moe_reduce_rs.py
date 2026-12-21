"""TileScale MoE reduce + reduce-scatter implementation (K-M.16 / #195).

Authored for VeriTile against the pinned TileScale API
(tile-ai/tilescale@71e71457d40ed6e6a2dad297936bfdbff21d104b, inventoried in
bench/tilelang/overlap/SOURCES.md and documents/dist/TileScaleSubset.md; this
kernel does not run at the DeepEP v1 pin 9ba8a605 where T.wait_eq lacks
scope/semantics keywords),
mirroring the repaired Triton-distributed D4 moe_reduce_rs protocol
(bench/dist/moe/moe_reduce_rs/moe_reduce_rs_fixed.py).

Key protocol properties carried over from D4:
1. Producer grouped-GEMM last-arriver counter uses GPU-scope `acq_rel`
   (`T.atom_add(..., scope="gpu", sem="acq_rel")`) before GPU-scope `release`
   publication of `gemm_done_flag[group_id]` and counter reset to 0.
2. Host orchestration clears `gemm_done_flag` BEFORE
   `ctx.reduce_stream.wait_stream(current_stream)` so context reuse cannot
   observe a stale 1 from the previous invocation.
3. Consumer top-k reduction + intra-node all-to-all scatter waits GPU-scope
   `acquire` on `gemm_done_flag[n_chunk]`, sums `TOPK` expert slots per token,
   scatters peer shards via `T.put_block`, synchronizes cross-rank completion
   with explicit system-scope `T.st(..., scope="sys", sem="release", dst_pe=peer)` and
   `T.wait_eq(..., scope="sys", semantics="acquire")` on `symm_ready` (avoiding
   reliance on `T.barrier_blocks` exit acquire, E-TS19), and sums all ranks'
   scattered shards into `output`.

No GPU runtime is required to parse or AST-scan this file; `moe_reduce_rs_python_ref`
provides a dependency-free pure-Python reference for the two-rank concrete fixture.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Sequence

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
class MoEReduceRSContext:
    """Pre-allocated symmetric and local synchronization state for TileScale MoE RS."""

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
    symm_ready: object
    symm_reduced_topk: object
    reduce_stream: object = field(default=None)


def create_moe_rs_context(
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
) -> MoEReduceRSContext:
    """Create local and symmetric buffers for TileScale MoE reduce-scatter."""
    assert max_token_num % topk == 0, "max_token_num must be divisible by topk"
    assert (max_token_num // topk) % world_size == 0, "ntokens must be divisible by world_size"
    device = torch.cuda.current_device()
    ntokens = max_token_num // topk
    gemm_counter = torch.zeros((n_chunks_max,), dtype=torch.uint32, device=device)
    gemm_done_flag = torch.zeros((n_chunks_max,), dtype=torch.int32, device=device)
    symm_ready = allocator.alloc_symm((world_size, world_size), dtype=torch.int32)
    symm_ready.zero_()
    symm_reduced_topk = allocator.alloc_symm((ntokens, hidden_dim), dtype=input_dtype)
    reduce_stream = torch.cuda.Stream(priority=-1)
    torch.distributed.barrier()
    torch.cuda.synchronize()
    return MoEReduceRSContext(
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
        symm_ready=symm_ready,
        symm_reduced_topk=symm_reduced_topk,
        reduce_stream=reduce_stream,
    )


def moe_gather_rs_grouped_gemm_kernel(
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
                    # Inline gather_index (avoid tirx.Bind inside T.Pipelined under 71e7145 WS/MVB).
                    A_shared[i, k] = A[gather_index[pid_m * BLOCK_M + i], ko * BLOCK_K + k]
                T.copy(
                    B[expert_id, ko * BLOCK_K : (ko + 1) * BLOCK_K, pid_n * BLOCK_N : (pid_n + 1) * BLOCK_N],
                    B_shared,
                )
                T.gemm(A_shared, B_shared, C_local)

            T.copy(C_local, C_shared)
            for i, j in T.Parallel(BLOCK_M, BLOCK_N):
                row_idx = gather_index[pid_m * BLOCK_M + i]
                C[row_idx, pid_n * BLOCK_N + j] = C_shared[i, j]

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


def reduce_topk_reduce_scatter_a2a_kernel(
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
    """TileScale MoE top-k reduction + intra-node all-to-all reduce-scatter kernel.

    Each rank:
    1. Waits GPU-acquire on its local `gemm_done_flag[n_chunk] == 1`.
    2. Sums `TOPK` expert rows per token for every destination peer shard.
    3. Scatters each peer shard via `T.put_block` into peer's `symm_reduced_topk`.
    4. Publishes system-scope release `symm_ready[peer, rank] = 1` and waits
       system-scope acquire on `symm_ready[rank, src_rank] == 1` for every peer.
    5. Reduces `symm_reduced_topk[src_rank]` across all ranks into local `output`.
    """
    ntokens_per_rank = ntokens // WORLD_SIZE
    n_per_chunk = N // N_CHUNKS

    # Return PrimFunc directly for tilelang.compile (inner @tilelang.jit rejects PrimFunc).
    @T.prim_func
    def main(
        grouped_gemm_out: T.Tensor((ntokens * TOPK, N), dtype),
        symm_reduced_topk: T.Tensor((ntokens, N), dtype),
        output: T.Tensor((ntokens_per_rank, N), dtype),
        gemm_done_flag: T.Tensor((N_CHUNKS,), "int32"),
        symm_ready: T.Tensor((WORLD_SIZE, WORLD_SIZE), "int32"),
    ):
        with T.Kernel(1, threads=threads) as pid:
            rank = T.get_rank()
            num_ranks = T.get_num_ranks()
            tx = T.get_thread_binding(0)

            local_acc = T.alloc_fragment((BLOCK_M, BLOCK_N), accum_dtype)
            local_stage = T.alloc_shared((BLOCK_M, BLOCK_N), dtype)
            final_acc = T.alloc_fragment((BLOCK_M, BLOCK_N), accum_dtype)
            final_stage = T.alloc_shared((BLOCK_M, BLOCK_N), dtype)

            # Phase 1: Wait for each GEMM chunk, reduce top-k, and scatter to every peer.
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
                for peer in T.serial(num_ranks):
                    src_token_base = peer * ntokens_per_rank
                    dst_row_base = rank * ntokens_per_rank
                    for m_tile in T.serial(T.ceildiv(ntokens_per_rank, BLOCK_M)):
                        for n_tile in T.serial(T.ceildiv(n_per_chunk, BLOCK_N)):
                            T.clear(local_acc)
                            for k in T.serial(TOPK):
                                for i, j in T.Parallel(BLOCK_M, BLOCK_N):
                                    tok = src_token_base + m_tile * BLOCK_M + i
                                    col = col_base + n_tile * BLOCK_N + j
                                    local_acc[i, j] = local_acc[i, j] + T.cast(
                                        grouped_gemm_out[tok * TOPK + k, col],
                                        accum_dtype,
                                    )
                            T.copy(local_acc, local_stage)
                            T.sync_threads()
                            T.put_block(
                                T.address_of(local_stage[0, 0]),
                                T.address_of(
                                    symm_reduced_topk[
                                        dst_row_base + m_tile * BLOCK_M,
                                        col_base + n_tile * BLOCK_N,
                                    ]
                                ),
                                BLOCK_M * BLOCK_N,
                                peer,
                            )
                            T.sync_threads()

            # Phase 2: Explicit cross-rank release/acquire handshake on symm_ready.
            T.sync_threads()
            if tx == 0:
                for peer in T.serial(num_ranks):
                    if peer != rank:
                        T.st(
                            symm_ready[peer, rank],
                            1,
                            scope="sys",
                            sem="release",
                            dst_pe=peer,
                        )
                for src_rank in T.serial(num_ranks):
                    if src_rank != rank:
                        T.wait_eq(
                            symm_ready[rank, src_rank],
                            1,
                            scope="sys",
                            semantics="acquire",
                        )
            T.sync_threads()

            # Phase 3: Final cross-rank reduction over all scattered rank shards.
            for n_chunk in T.serial(N_CHUNKS):
                col_base = n_chunk * n_per_chunk
                for m_tile in T.serial(T.ceildiv(ntokens_per_rank, BLOCK_M)):
                    for n_tile in T.serial(T.ceildiv(n_per_chunk, BLOCK_N)):
                        T.clear(final_acc)
                        for src_rank in T.serial(num_ranks):
                            for i, j in T.Parallel(BLOCK_M, BLOCK_N):
                                row = src_rank * ntokens_per_rank + m_tile * BLOCK_M + i
                                col = col_base + n_tile * BLOCK_N + j
                                final_acc[i, j] = final_acc[i, j] + T.cast(
                                    symm_reduced_topk[row, col],
                                    accum_dtype,
                                )
                        T.copy(final_acc, final_stage)
                        for i, j in T.Parallel(BLOCK_M, BLOCK_N):
                            output[m_tile * BLOCK_M + i, col_base + n_tile * BLOCK_N + j] = final_stage[i, j]

    return main


def run_moe_reduce_rs_tilescale(
    x,
    weights,
    gather_index,
    expert_index,
    ctx: MoEReduceRSContext,
    n_chunks: int = 1,
    block_m: int = 64,
    block_n: int = 64,
    block_k: int = 32,
):
    """Host launcher for TileScale MoE reduce + reduce-scatter.

    Preserves the repaired D4 host flag-reset order: `ctx.gemm_done_flag.zero_()`
    executes on `current_stream` BEFORE `ctx.reduce_stream.wait_stream(current_stream)`.
    """
    M, K = x.shape
    N = weights.shape[-1]
    assert M <= ctx.max_M and M % ctx.topk == 0
    assert N == ctx.N and N % n_chunks == 0
    ntokens = M // ctx.topk
    ntokens_per_rank = ntokens // ctx.num_ranks

    current_stream = torch.cuda.current_stream()
    # Repaired D4 reset order: zero ready flags BEFORE stream capture.
    ctx.gemm_done_flag.zero_()
    ctx.reduce_stream.wait_stream(current_stream)
    with torch.cuda.stream(ctx.reduce_stream):
        ctx.symm_ready.zero_()
        torch.distributed.barrier()

    grouped_gemm_out = torch.empty((M, N), dtype=ctx.dtype, device=x.device)
    out = torch.empty((ntokens_per_rank, N), dtype=ctx.dtype, device=x.device)

    prod_kernel = moe_gather_rs_grouped_gemm_kernel(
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
        cons_kernel = reduce_topk_reduce_scatter_a2a_kernel(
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
            ctx.symm_reduced_topk,
            out,
            ctx.gemm_done_flag,
            ctx.symm_ready,
        )

    current_stream.wait_stream(ctx.reduce_stream)
    return out


def run_moe_reduce_rs_reference(grouped_gemm_out, topk: int):
    """Sequential PyTorch post-GEMM reference matching D4 run_moe_reduce_rs_triton_non_overlap."""
    M, N = grouped_gemm_out.shape
    ntokens = M // topk
    world_size = torch.distributed.get_world_size()
    out = torch.empty((ntokens // world_size, N), dtype=grouped_gemm_out.dtype, device=grouped_gemm_out.device)
    out_reduce_topk = torch.sum(grouped_gemm_out.reshape(ntokens, topk, N), dim=1, keepdim=False)
    torch.distributed.reduce_scatter_tensor(out, out_reduce_topk)
    return out


# Concrete two-rank fixture shared with the Lean two-rank interpreter witness
# (`bench/tilelang/moe/moe_reduce_rs/Contract.lean` and `Kernels.lean`).
# Layout: [rank][token][slot][col], shape (2, 2, 2, 2).
# All inputs, top-k subtotals, and reduce-scatter outputs are small positive
# integers exact in BF16, FP16, FP32, and Nat.
TWO_RANK_FIXTURE: List[List[List[List[int]]]] = [
    # Rank 0: token 0 subtotal = [4, 7], token 1 subtotal = [7, 10]
    [
        [[1, 2], [3, 5]],
        [[2, 4], [5, 6]],
    ],
    # Rank 1: token 0 subtotal = [9, 12], token 1 subtotal = [10, 11]
    [
        [[7, 11], [2, 1]],
        [[6, 8], [4, 3]],
    ],
]

TWO_RANK_EXPECTED: List[List[int]] = [
    [13, 19],  # Rank 0 output for token 0: [4 + 9, 7 + 12]
    [17, 21],  # Rank 1 output for token 1: [7 + 10, 10 + 11]
]


def moe_reduce_rs_python_ref(
    per_rank_gemm_out: Sequence[Sequence[Sequence[Sequence[int]]]],
) -> List[List[int]]:
    """Dependency-free pure-Python reference for post-GEMM MoE top-k reduce + reduce-scatter.

    `per_rank_gemm_out[r][tok][slot][col]` gives rank `r`'s post-GEMM output for
    global token `tok`, expert slot `slot`, and hidden column `col`, assuming
    one token per rank (`ntokens == world_size`).
    """
    world_size = len(per_rank_gemm_out)
    assert world_size > 0
    ntokens = len(per_rank_gemm_out[0])
    assert ntokens == world_size
    topk = len(per_rank_gemm_out[0][0])
    cols = len(per_rank_gemm_out[0][0][0])

    # Step 1: local top-k reduction + scatter into symm_reduced_topk[dst][src][col]
    symm = [[[0 for _ in range(cols)] for _ in range(world_size)] for _ in range(world_size)]
    for src in range(world_size):
        for dst in range(world_size):
            for c in range(cols):
                symm[dst][src][c] = sum(per_rank_gemm_out[src][dst][k][c] for k in range(topk))

    # Step 2: per-rank cross-rank reduction into output[dst][col]
    out = [[0 for _ in range(cols)] for _ in range(world_size)]
    for dst in range(world_size):
        for c in range(cols):
            out[dst][c] = sum(symm[dst][src][c] for src in range(world_size))
    return out
