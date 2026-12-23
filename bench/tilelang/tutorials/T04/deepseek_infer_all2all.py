"""TileScale port of Tutorial 04 (K6): DeepSeek-style Low-Latency All-to-All (#2587).

Authored project kernel targeting the pinned TileScale API
(`tile-ai/tilescale@71e71457d40ed6e6a2dad297936bfdbff21d104b`, inventoried in
`documents/dist/TileScaleSubset.md` and `documents/dist/PrimitiveSources.md` §§5.5-5.6).
This port does not target the DeepEP v1 pin `9ba8a605`, where `T.wait_eq` lacks
`scope`/`semantics` keyword arguments.

Algorithm and synchronization mirror the repaired BF16 Dispatch (`MODE=0`) and Combine
(`MODE=1`) protocol of `bench/dist/tutorials/T04/04-deepseek-infer-all2all-fixed.py`
(`all_to_all_kernel`) and `bench/dist/tutorials/T04/Kernels.lean`:
- Grid has `WORLD_SIZE` CTAs; CTA `pid` handles traffic with target peer `pid`.
- Each CTA reads its token range `[m_st, m_ed)` from `send_splits_cumsum` at
  `exp_st = pid * EXPERTS_PER_RANK`, `exp_ed = exp_st + EXPERTS_PER_RANK`.
- Dispatch (`MODE == 0`):
    1. Threads build the `(EXPERTS_PER_RANK + 1)` int32 split header in `splits_src`
       (per-expert counts followed by return offset `m_st`) and stage rows `[m_st, m_ed)`
       from `send_tensor` into symmetric `data_src` via local `T.put_block(..., dst_pe=-1)`.
    2. Entry CTA barrier (`T.sync_threads()`, matching repaired T04 `04-deepseek-infer-all2all-fixed.py:233`).
    3. Per-row remote `T.put_block` of `HIDDEN` elements into peer `pid`'s double-buffered
       `data_dst` at `ACT_POS * WORLD_SIZE * MAX_M + rank * MAX_M + row`, plus a remote
       `T.put_block` of `EXPERTS_PER_RANK + 1` int32 header entries into peer `pid`'s
       `splits_dst` at `ACT_POS * (NUM_TOT_EXPERTS + WORLD_SIZE) + rank * (EXPERTS_PER_RANK + 1)`.
- Combine (`MODE == 1`):
    1. Stages rows `[m_st, m_ed)` from `send_tensor` into symmetric `data_src` at
       `ACT_POS * WORLD_SIZE * MAX_M + pid * MAX_M + row` via local `T.put_block(..., dst_pe=-1)`.
    2. Entry CTA barrier (`T.sync_threads()`).
    3. Per-row remote `T.put_block` of `HIDDEN` elements into peer `pid`'s `data_dst` at
       `recv_offset[pid] + row`.
- Exit synchronization (both modes):
    1. Exit CTA barrier (`T.sync_threads()`, matching repaired T04 `04-deepseek-infer-all2all-fixed.py:264`).
    2. Thread 0 releases `signal[ACT_POS * WORLD_SIZE + rank] = CALL_COUNT` on `dst_pe=pid`
       (`scope="sys", sem="release"`) and waits with system-scope acquire on local
       `signal[ACT_POS * WORLD_SIZE + pid] == CALL_COUNT`.
    3. Trailing `T.sync_threads()`.

Scope note on optional `--online_quant_fp8`:
The optional inline FP8 pointer-reinterpretation branch of `04-deepseek-infer-all2all-fixed.py`
lines 186-216 and 250-259 (which casts a computed BF16 `data_src_ptr` via
`tl.cast(..., tl.pointer_type(tl.float8e4nv))`) is outside the TileScale `T.Tensor` surface
at `71e71457` (just as it is refused and excluded from the verified Triton-distributed K6
launches in `bench/dist/tutorials/T04/Kernels.lean`). Standalone FP8 quantization/dequantization
belong to K8 and K9.

TileScale 71e71457 conventions enforced here:
- `T.put_block(T.address_of(src), T.address_of(dst), CONST_ELEMS, dst_pe=...)` takes
  src first, dst second, and compile-time constant element counts (`HIDDEN`, `EXPERTS_PER_RANK + 1`).
- `T.st` and `T.wait_eq` take indexed buffer elements directly (no outer `T.address_of`).
- No `T.barrier_blocks` or `T.sync_blocks` (E-TS19), and no `T.ld(..., nc=True)` (E-TS5).
"""

try:
    import tilelang
    import tilelang.language as T
except ImportError:  # Allow pure-Python AST inspection and reference checks without TileScale installed.
    class _StubModule:
        class PassConfigKey:
            TL_DISABLE_WARP_SPECIALIZED = "tl.disable_warp_specialized"

        def jit(self, *args, **kwargs):
            if len(args) == 1 and callable(args[0]) and not kwargs:
                return args[0]
            return lambda fn: fn

        def prim_func(self, fn):
            return fn

        def __getattr__(self, _name):
            return self

        def __call__(self, *args, **kwargs):
            return self

    tilelang = _StubModule()
    T = _StubModule()


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True})
def all_to_all_kernel(
    WORLD_SIZE,
    HIDDEN,
    MAX_M,
    NUM_TOT_EXPERTS,
    MODE=0,
    CALL_COUNT=2,
    ACT_POS=0,
    THREADS=128,
    dtype="bfloat16",
):
    EXPERTS_PER_RANK = NUM_TOT_EXPERTS // WORLD_SIZE
    SPLITS_STRIDE = NUM_TOT_EXPERTS + WORLD_SIZE
    DATA_BANK_ROWS = WORLD_SIZE * MAX_M
    SEND_ROWS = MAX_M if MODE == 0 else DATA_BANK_ROWS
    DATA_SRC_ROWS = MAX_M if MODE == 0 else 2 * DATA_BANK_ROWS
    DATA_DST_ROWS = 2 * DATA_BANK_ROWS if MODE == 0 else MAX_M
    SPLITS_SRC_LEN = SPLITS_STRIDE if MODE == 0 else 2 * SPLITS_STRIDE
    SPLITS_DST_LEN = 2 * SPLITS_STRIDE if MODE == 0 else SPLITS_STRIDE

    @T.prim_func
    def main(
        send_tensor: T.Tensor((SEND_ROWS, HIDDEN), dtype),
        data_src: T.Tensor((DATA_SRC_ROWS, HIDDEN), dtype),
        data_dst: T.Tensor((DATA_DST_ROWS, HIDDEN), dtype),
        splits_src: T.Tensor((SPLITS_SRC_LEN,), "int32"),
        splits_dst: T.Tensor((SPLITS_DST_LEN,), "int32"),
        signal: T.Tensor((2 * WORLD_SIZE,), "int32"),
        send_splits_cumsum: T.Tensor((NUM_TOT_EXPERTS + 1,), "int32"),
        recv_offset: T.Tensor((WORLD_SIZE,), "int32"),
    ):
        with T.Kernel(WORLD_SIZE, threads=THREADS) as pid:
            rank = T.get_rank()
            tx = T.get_thread_binding(0)
            exp_st = pid * EXPERTS_PER_RANK
            exp_ed = exp_st + EXPERTS_PER_RANK
            m_st = send_splits_cumsum[exp_st]
            m_ed = send_splits_cumsum[exp_ed]
            num_rows_cur_block = m_ed - m_st

            if MODE == 0:
                split_src_base = exp_st + pid
                split_dst_base = ACT_POS * SPLITS_STRIDE + rank * (EXPERTS_PER_RANK + 1)
                for e in T.serial(tx, EXPERTS_PER_RANK, THREADS):
                    splits_src[split_src_base + e] = (
                        send_splits_cumsum[exp_st + e + 1] - send_splits_cumsum[exp_st + e]
                    )
                if tx == 0:
                    splits_src[split_src_base + EXPERTS_PER_RANK] = m_st
                for row in T.serial(num_rows_cur_block):
                    T.put_block(
                        T.address_of(send_tensor[m_st + row, 0]),
                        T.address_of(data_src[m_st + row, 0]),
                        HIDDEN,
                        dst_pe=-1,
                    )
                T.sync_threads()
                dst_row_base = ACT_POS * DATA_BANK_ROWS + rank * MAX_M
                for row in T.serial(num_rows_cur_block):
                    T.put_block(
                        T.address_of(data_src[m_st + row, 0]),
                        T.address_of(data_dst[dst_row_base + row, 0]),
                        HIDDEN,
                        dst_pe=pid,
                    )
                T.put_block(
                    T.address_of(splits_src[split_src_base]),
                    T.address_of(splits_dst[split_dst_base]),
                    EXPERTS_PER_RANK + 1,
                    dst_pe=pid,
                )
            else:
                src_row_base = ACT_POS * DATA_BANK_ROWS + pid * MAX_M
                dst_row_base = recv_offset[pid]
                for row in T.serial(num_rows_cur_block):
                    T.put_block(
                        T.address_of(send_tensor[m_st + row, 0]),
                        T.address_of(data_src[src_row_base + row, 0]),
                        HIDDEN,
                        dst_pe=-1,
                    )
                T.sync_threads()
                for row in T.serial(num_rows_cur_block):
                    T.put_block(
                        T.address_of(data_src[src_row_base + row, 0]),
                        T.address_of(data_dst[dst_row_base + row, 0]),
                        HIDDEN,
                        dst_pe=pid,
                    )

            T.sync_threads()
            if tx == 0:
                T.st(
                    signal[ACT_POS * WORLD_SIZE + rank],
                    CALL_COUNT,
                    scope="sys",
                    sem="release",
                    dst_pe=pid,
                )
                T.wait_eq(
                    signal[ACT_POS * WORLD_SIZE + pid],
                    CALL_COUNT,
                    scope="sys",
                    semantics="acquire",
                )
            T.sync_threads()

    return main


def _cumsum(xs):
    out = [0]
    acc = 0
    for x in xs:
        acc += x
        out.append(acc)
    return out


def reference_dispatch_combine(scattered_inputs_by_rank, expert_splits_by_rank, max_m, hidden, act_pos=0):
    """Pure-Python reference executing K6 dispatch (MODE=0) followed by combine (MODE=1)."""
    world_size = len(scattered_inputs_by_rank)
    num_tot_experts = len(expert_splits_by_rank[0])
    if num_tot_experts % world_size != 0:
        raise ValueError("num_tot_experts must be divisible by world_size")
    epr = num_tot_experts // world_size
    splits_stride = num_tot_experts + world_size
    data_bank_rows = world_size * max_m

    send_buf = [[[0] * hidden for _ in range(max_m)] for _ in range(world_size)]
    recv_buf = [[[0] * hidden for _ in range(2 * data_bank_rows)] for _ in range(world_size)]
    split_send = [[0] * splits_stride for _ in range(world_size)]
    split_recv = [[0] * (2 * splits_stride) for _ in range(world_size)]
    signals = [[0] * (2 * world_size) for _ in range(world_size)]

    # Dispatch (MODE=0, call_count=2)
    for rank in range(world_size):
        cs = _cumsum(expert_splits_by_rank[rank])
        for pid in range(world_size):
            exp_st = pid * epr
            exp_ed = exp_st + epr
            m_st, m_ed = cs[exp_st], cs[exp_ed]
            nrows = m_ed - m_st
            if nrows > max_m:
                raise ValueError(f"rank {rank} -> {pid} exceeds max_m={max_m}")
            s_base = exp_st + pid
            d_base = act_pos * splits_stride + rank * (epr + 1)
            for e in range(epr):
                split_send[rank][s_base + e] = cs[exp_st + e + 1] - cs[exp_st + e]
            split_send[rank][s_base + epr] = m_st
            for row in range(nrows):
                send_buf[rank][m_st + row] = list(scattered_inputs_by_rank[rank][m_st + row])
            dst_row_base = act_pos * data_bank_rows + rank * max_m
            for row in range(nrows):
                recv_buf[pid][dst_row_base + row] = list(send_buf[rank][m_st + row])
            for j in range(epr + 1):
                split_recv[pid][d_base + j] = split_send[rank][s_base + j]
            signals[pid][act_pos * world_size + rank] = 2

    for rank in range(world_size):
        for pid in range(world_size):
            if signals[rank][act_pos * world_size + pid] != 2:
                raise RuntimeError("missing dispatch signal")

    # Host unpack between dispatch and combine (matching T04:576-603)
    dispatched_by_rank = []
    combine_offsets_by_rank = []
    combine_splits_by_rank = []
    for rank in range(world_size):
        s_off = act_pos * splits_stride
        d_off = act_pos * data_bank_rows
        dis_splits = split_recv[rank][s_off : s_off + splits_stride]
        combine_offset = [dis_splits[(r + 1) * (epr + 1) - 1] for r in range(world_size)]
        combine_splits = []
        tokens = []
        for src in range(world_size):
            per_src = dis_splits[src * (epr + 1) : src * (epr + 1) + epr]
            combine_splits.extend(per_src)
            ntk = sum(per_src)
            for row in range(ntk):
                tokens.append(list(recv_buf[rank][d_off + src * max_m + row]))
        dispatched_by_rank.append(tokens)
        combine_offsets_by_rank.append(combine_offset)
        combine_splits_by_rank.append(combine_splits)

    # Clear send_buf to verify combine writes all rows back.
    combined_dst = [[[0] * hidden for _ in range(max_m)] for _ in range(world_size)]

    # Combine (MODE=1, call_count=3)
    for rank in range(world_size):
        cs = _cumsum(combine_splits_by_rank[rank])
        for pid in range(world_size):
            exp_st = pid * epr
            exp_ed = exp_st + epr
            m_st, m_ed = cs[exp_st], cs[exp_ed]
            nrows = m_ed - m_st
            src_row_base = act_pos * data_bank_rows + pid * max_m
            dst_row_base = combine_offsets_by_rank[rank][pid]
            for row in range(nrows):
                recv_buf[rank][src_row_base + row] = list(dispatched_by_rank[rank][m_st + row])
            for row in range(nrows):
                combined_dst[pid][dst_row_base + row] = list(recv_buf[rank][src_row_base + row])
            signals[pid][act_pos * world_size + rank] = 3

    for rank in range(world_size):
        for pid in range(world_size):
            if signals[rank][act_pos * world_size + pid] != 3:
                raise RuntimeError("missing combine signal")

    return dict(
        dispatched=dispatched_by_rank,
        combined=[combined_dst[r][: len(scattered_inputs_by_rank[r])] for r in range(world_size)],
        signals=signals,
    )
