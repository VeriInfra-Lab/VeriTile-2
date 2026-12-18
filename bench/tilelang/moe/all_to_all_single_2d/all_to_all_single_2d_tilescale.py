# Newly written TileScale port matching MoE D1 (all_to_all_single_2d) data flow (K-M.14, #193).
# Target TileScale API pin: 71e71457d40ed6e6a2dad297936bfdbff21d104b (71e71457).
# Pinned TileScale has no all_to_all_single_2d kernel (see scripts/census/targets.tsv and
# documents/dist/TileScaleSubset.md). This kernel targets the 71e71457 API surface only:
# it does NOT run at the DeepEP v1 pin 9ba8a605d347f600a95d0275e2639cb00122c084 (where
# T.wait_eq takes no scope/semantics kwargs), and the DeepEP v1 bridge assumption
# deepep_v1_calls_read_by_main_rows does not cover these calls.
#
# TileScale 71e71457 call conventions enforced here (and checked by check_sources.py):
#   - Every cross-rank T.st passes dst_pe=<peer> explicitly (default dst_pe=-1 is local PE).
#   - T.put_block takes (T.address_of(src), T.address_of(dst), HIDDEN_DIM, dst_pe=...)
#     with src FIRST, dst SECOND, and compile-time constant element count HIDDEN_DIM
#     inside a per-row T.serial(n_rows) loop (never bytes, never runtime size).
#   - T.st and T.wait_eq apply address_of internally and take the indexed buffer element
#     directly (no outer T.address_of).
#
# Data flow matches the repaired D1 all_to_all_single_2d_fixed.py two-phase exchange:
#   Phase 1 (all_to_all_single_2d_send): each rank pushes variable-length BF16 row slices
#     from local send_buf into peer tgt_rank's fixed-stride recv_buf[rank * MAX_M ..] via
#     T.put_block, synchronizes the CTA (T.sync_threads), and publishes a system-scope
#     release flag T.st(sync_flags[rank], 1, scope="sys", sem="release", dst_pe=tgt_rank).
#   Phase 2 (cp_from_recv_buf): each CTA pid waits with system-scope acquire on
#     T.wait_eq(sync_flags[pid], 1, scope="sys", semantics="acquire"), synchronizes the CTA,
#     unpacks recv_buf[pid * MAX_M ..] into contiguous output[output_row_offset ..] via
#     local T.put_block(..., dst_pe=-1), synchronizes the CTA, and completes a system-scope
#     release/acquire done_flags handshake matching D1's trailing barrier before returning.
#
# Primitives cited in documents/dist/PrimitiveSources.md §5.5 and TileScaleSubset.md:
#   T.get_rank, T.get_num_ranks (E-TS2), T.put_block + T.address_of (E-TS1, E-TS3, W1),
#   T.st (E-TS5, E-TS13, A1(c), A8), T.wait_eq (E-TS6, E-TS13, A1(c), A8),
#   T.sync_threads (E-TS15, A5(a)).

try:
    import tilelang.language as T
except ImportError:  # Allow pure-Python AST inspection and reference execution without TileScale installed.
    T = None


def all_to_all_single_2d_send(WORLD_SIZE, MAX_M, HIDDEN_DIM, NUM_SM, THREADS=128):
    @T.prim_func
    def main(
        send_buf: T.Tensor((WORLD_SIZE * MAX_M, HIDDEN_DIM), "bfloat16"),
        recv_buf: T.Tensor((WORLD_SIZE * MAX_M, HIDDEN_DIM), "bfloat16"),
        input_splits: T.Tensor((WORLD_SIZE,), "int32"),
        sync_flags: T.Tensor((WORLD_SIZE,), "int32"),
    ):
        with T.Kernel(NUM_SM, threads=THREADS) as bx:
            rank = T.get_rank()
            world_size = T.get_num_ranks()
            tx = T.get_thread_binding()
            for tgt_rank in T.serial(bx, world_size, NUM_SM):
                input_row_start = T.alloc_var("int32")
                input_row_start = 0
                for k in T.serial(tgt_rank):
                    input_row_start += input_splits[k]
                n_rows = input_splits[tgt_rank]
                for row in T.serial(n_rows):
                    T.put_block(
                        T.address_of(send_buf[input_row_start + row, 0]),
                        T.address_of(recv_buf[rank * MAX_M + row, 0]),
                        HIDDEN_DIM,
                        dst_pe=tgt_rank,
                    )
                T.sync_threads()
                if tx == 0:
                    T.st(sync_flags[rank], 1, scope="sys", sem="release", dst_pe=tgt_rank)

    return main


def cp_from_recv_buf(WORLD_SIZE, MAX_M, HIDDEN_DIM, THREADS=128):
    @T.prim_func
    def main(
        recv_buf: T.Tensor((WORLD_SIZE * MAX_M, HIDDEN_DIM), "bfloat16"),
        output: T.Tensor((WORLD_SIZE * MAX_M, HIDDEN_DIM), "bfloat16"),
        output_splits: T.Tensor((WORLD_SIZE,), "int32"),
        sync_flags: T.Tensor((WORLD_SIZE,), "int32"),
        done_flags: T.Tensor((WORLD_SIZE,), "int32"),
    ):
        with T.Kernel(WORLD_SIZE, threads=THREADS) as pid:
            rank = T.get_rank()
            tx = T.get_thread_binding()
            if tx == 0:
                T.wait_eq(sync_flags[pid], 1, scope="sys", semantics="acquire")
            T.sync_threads()
            output_row_offset = T.alloc_var("int32")
            output_row_offset = 0
            for k in T.serial(pid):
                output_row_offset += output_splits[k]
            n_rows = output_splits[pid]
            for row in T.serial(n_rows):
                T.put_block(
                    T.address_of(recv_buf[pid * MAX_M + row, 0]),
                    T.address_of(output[output_row_offset + row, 0]),
                    HIDDEN_DIM,
                    dst_pe=-1,
                )
            T.sync_threads()
            if tx == 0:
                T.st(done_flags[rank], 1, scope="sys", sem="release", dst_pe=pid)
                T.wait_eq(done_flags[pid], 1, scope="sys", semantics="acquire")

    return main


def reference_all_to_all_single_2d(send_bufs, input_splits_by_rank, max_m, hidden_dim):
    """Pure-Python reference matching the two-phase slotted-recv then compact-output flow."""
    world_size = len(send_bufs)
    recv_bufs = [[[0] * hidden_dim for _ in range(world_size * max_m)] for _ in range(world_size)]
    sync_flags = [[0] * world_size for _ in range(world_size)]
    done_flags = [[0] * world_size for _ in range(world_size)]

    # Phase 1: all_to_all_single_2d_send
    for rank in range(world_size):
        splits = input_splits_by_rank[rank]
        for tgt_rank in range(world_size):
            row_start = sum(splits[:tgt_rank])
            n_rows = splits[tgt_rank]
            if n_rows > max_m:
                raise ValueError(f"split {n_rows} exceeds max_m={max_m}")
            for r in range(n_rows):
                recv_bufs[tgt_rank][rank * max_m + r] = list(send_bufs[rank][row_start + r])
            sync_flags[tgt_rank][rank] = 1

    # Phase 2: cp_from_recv_buf
    outputs = []
    for rank in range(world_size):
        out_splits = [input_splits_by_rank[src][rank] for src in range(world_size)]
        out_buf = [[0] * hidden_dim for _ in range(world_size * max_m)]
        for pid in range(world_size):
            if sync_flags[rank][pid] != 1:
                raise RuntimeError("missing sync flag")
            row_off = sum(out_splits[:pid])
            n_rows = out_splits[pid]
            for r in range(n_rows):
                out_buf[row_off + r] = list(recv_bufs[rank][pid * max_m + r])
            done_flags[pid][rank] = 1
        outputs.append(out_buf)

    for rank in range(world_size):
        for pid in range(world_size):
            if done_flags[rank][pid] != 1:
                raise RuntimeError("missing done flag")

    return dict(recv_bufs=recv_bufs, outputs=outputs, sync_flags=sync_flags, done_flags=done_flags)
