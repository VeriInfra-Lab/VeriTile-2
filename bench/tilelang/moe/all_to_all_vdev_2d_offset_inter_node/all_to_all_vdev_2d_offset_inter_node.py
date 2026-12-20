"""Project-authored TileScale inter-node variable-size 2D-offset all-to-all (K-M.21, #286).

Authorship & API Pin Notice:
  This file is **project-authored** (NOT vendored from upstream TileScale). Upstream
  `tile-ai/tilescale@71e71457d40ed6e6a2dad297936bfdbff21d104b` (`71e71457`) contains no
  `all_to_all_vdev_2d_offset_inter_node` kernel (see `scripts/census/targets.tsv` and
  `documents/dist/TileScaleSubset.md`). This kernel targets the pinned `71e71457` API
  surface only: it does NOT run at the DeepEP v1 pin
  `9ba8a605d347f600a95d0275e2639cb00122c084` (where `T.wait_eq` lacks `scope`/`semantics`
  kwargs), and the DeepEP v1 bridge assumption does not cover these calls.

Data-flow port of repaired Triton-distributed D3 (`all_to_all_vdev_2d_offset_inter_node_fixed.py`,
two-hop relay + intra-node forwarding protocol) onto TileScale `71e71457` primitives:
  - Phase 1 (CTA 0): compute per-node exclusive offsets `per_node_offsets`, and when
    `not HAS_INPUT_OFF`, compute outgoing exclusive row offsets `in_offsets` from `in_splits`;
    when `HAS_INPUT_OFF` is True, consume caller-provided `in_offsets` directly. Followed by
    intra-rank GPU-scope grid handoff GR1 (`ts_grid_flags[0..1]`).
  - Phase 2 (CTA 0 || CTA 1):
    * CTA 0 exchanges splits and per-node offsets into peer `recv_splits_offsets` via plain
      peer-remapped `T.st(..., scope="gpu", sem="weak", dst_pe=d)`, then publishes and waits
      on system-scope `ts_meta_flags` (`T.st` `"sys"`/`"release"` + `T.wait_eq` `"sys"`/`"acquire"`).
    * CTA 1 pushes Hop-1 token payloads (`T.put_block`, W1 plain) and C10 relay descriptors
      (`ts_relay_splits`, `ts_relay_offsets`) to each target node's relay rank
      `tgt_relay = tgt_node * LOCAL_WORLD_SIZE + local_rank`, then publishes system-scope
      `ts_relay_flags[node_id] = 1` to `tgt_relay`.
  - Phase 3 (CTA 0 + GR2):
    * CTA 0 copies `recv_splits_offsets[0:WORLD_SIZE]` into `out_splits` and scans into
      `out_offsets`.
    * CTA 0 waits (`T.wait_eq`, `"sys"`/`"acquire"`) on `ts_relay_flags[sn]` for every source
      node `sn`, forwards each received relay segment into same-node reader `d`'s symmetric
      `fwd_buffer` via `T.put_block`, and signals `ts_fwd_flags[local_rank] = 1` (`"sys"`/`"release"`)
      to each same-node reader `d`.
    * Followed by intra-rank GPU-scope grid handoff GR2 (`ts_grid_flags[2..3]`).
  - Phase 4 (All CTAs + GR3):
    * Each CTA waits (`T.wait_eq`, `"sys"`/`"acquire"`) on `ts_fwd_flags[pid]`, reads
      `out_splits` and `out_offsets`, and pulls its assigned source rows from local `fwd_buffer`
      into compact `output` via `T.get_block`.
    * Followed by intra-rank GPU-scope grid handoff GR3 (`ts_grid_flags[4..5]`).
  - Phase 5 (CTA 0):
    * System-scope completion handshake on `ts_comp_flags` before kernel exit.

Deliberately avoids `T.barrier_blocks` (E-TS19: no exit acquire) and `T.sync_blocks`.
Also includes two pure-TileLang local helper kernels (`local_prefix_scan`, `local_row_copy`)
quoted verbatim in `Kernels.lean` with `Program.accepted = true` and `fastMath = some false`,
plus a dependency-free pure-Python simulation reference and concrete 2-node x 2-rank fixture.
"""
# Eager annotations required for TileScale @T.prim_func T.Tensor parameter resolution (no PEP 563).

try:
    import tilelang
    import tilelang.language as T
except ImportError:  # Allow dependency-free AST inspection and simulation without TileScale installed.
    class _StubModule:
        class PassConfigKey:
            TL_ENABLE_FAST_MATH = "tl.enable_fast_math"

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


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
def local_prefix_scan(InSplits, N):
    InSplits: T.Tensor([N], T.int32)
    OutOffsets = T.empty([N], T.int32)
    with T.Kernel(1, threads=1) as pid:
        acc = T.alloc_fragment([1], T.int32)
        acc[0] = 0
        for k in T.Serial(N):
            OutOffsets[k] = acc[0]
            acc[0] = acc[0] + InSplits[k]
    return OutOffsets


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
def local_row_copy(FwdBuf, OutSplits, OutOffsets, NumSrc, MaxNumToken, H):
    FwdBuf: T.Tensor([NumSrc * MaxNumToken, H], T.bfloat16)
    OutSplits: T.Tensor([NumSrc], T.int32)
    OutOffsets: T.Tensor([NumSrc], T.int32)
    Output = T.empty([NumSrc * MaxNumToken, H], T.bfloat16)
    with T.Kernel(NumSrc, threads=1) as s:
        cnt = OutSplits[s]
        dst_off = OutOffsets[s]
        for r in T.Serial(cnt):
            for c in T.Serial(H):
                Output[dst_off + r, c] = FwdBuf[s * MaxNumToken + r, c]
    return Output


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
def all_to_all_vdev_2d_offset_inter_node(
    WORLD_SIZE,
    LOCAL_WORLD_SIZE,
    MAX_NUM_TOKEN,
    TOKEN_LEN_ELEM,
    HAS_INPUT_OFF=False,
    THREADS=128,
):
    NNODES = WORLD_SIZE // LOCAL_WORLD_SIZE

    @T.prim_func
    def main(
        in_splits: T.Tensor((WORLD_SIZE,), "int32"),
        in_offsets: T.Tensor((WORLD_SIZE,), "int32"),
        per_node_offsets: T.Tensor((WORLD_SIZE,), "int32"),
        recv_splits_offsets: T.Tensor((2 * WORLD_SIZE,), "int32"),
        out_splits: T.Tensor((WORLD_SIZE,), "int32"),
        out_offsets: T.Tensor((WORLD_SIZE,), "int32"),
        ts_relay_splits: T.Tensor((WORLD_SIZE,), "int32"),
        ts_relay_offsets: T.Tensor((WORLD_SIZE,), "int32"),
        ts_meta_flags: T.Tensor((WORLD_SIZE,), "int32"),
        ts_relay_flags: T.Tensor((NNODES,), "int32"),
        ts_fwd_flags: T.Tensor((LOCAL_WORLD_SIZE,), "int32"),
        ts_grid_flags: T.Tensor((6,), "int32"),
        ts_comp_flags: T.Tensor((WORLD_SIZE,), "int32"),
        input_buf: T.Tensor((WORLD_SIZE * MAX_NUM_TOKEN, TOKEN_LEN_ELEM), "bfloat16"),
        transfer_buffer: T.Tensor((NNODES * MAX_NUM_TOKEN, TOKEN_LEN_ELEM), "bfloat16"),
        fwd_buffer: T.Tensor((WORLD_SIZE * MAX_NUM_TOKEN, TOKEN_LEN_ELEM), "bfloat16"),
        output: T.Tensor((WORLD_SIZE * MAX_NUM_TOKEN, TOKEN_LEN_ELEM), "bfloat16"),
    ):
        with T.Kernel(2, threads=THREADS) as pid:
            rank = T.get_rank()
            num_ranks = T.get_num_ranks()
            tx = T.get_thread_binding(0)
            node_id = rank // LOCAL_WORLD_SIZE
            local_rank = rank % LOCAL_WORLD_SIZE

            # Phase 1: build local per-node offsets and (if not HAS_INPUT_OFF) outgoing input offsets
            if pid == 0:
                if tx == 0:
                    for tn in T.serial(NNODES):
                        node_acc = T.alloc_var("int32")
                        node_acc = 0
                        for lr in T.serial(LOCAL_WORLD_SIZE):
                            d = tn * LOCAL_WORLD_SIZE + lr
                            per_node_offsets[d] = node_acc
                            node_acc = node_acc + in_splits[d]
                    if not HAS_INPUT_OFF:
                        in_acc = T.alloc_var("int32")
                        in_acc = 0
                        for d in T.serial(WORLD_SIZE):
                            in_offsets[d] = in_acc
                            in_acc = in_acc + in_splits[d]
                T.sync_threads()

            # Intra-rank GPU-scope grid handoff GR1 (Phase 1 -> Phase 2)
            T.sync_threads()
            if tx == 0:
                T.st(ts_grid_flags[pid], 1, scope="gpu", sem="release")
                T.wait_eq(ts_grid_flags[1 - pid], 1, scope="gpu", semantics="acquire")
            T.sync_threads()

            # Phase 2 & Phase 3: CTA 0 exchanges metadata + forwards Hop-2; CTA 1 pushes Hop-1 to relays
            if pid == 0:
                if tx == 0:
                    for d in T.serial(WORLD_SIZE):
                        sv = in_splits[d]
                        pv = per_node_offsets[d]
                        T.st(recv_splits_offsets[rank], sv, scope="gpu", sem="weak", dst_pe=d)
                        T.st(recv_splits_offsets[WORLD_SIZE + rank], pv, scope="gpu", sem="weak", dst_pe=d)
                    for d in T.serial(WORLD_SIZE):
                        T.st(ts_meta_flags[rank], 1, scope="sys", sem="release", dst_pe=d)
                    for src in T.serial(WORLD_SIZE):
                        T.wait_eq(ts_meta_flags[src], 1, scope="sys", semantics="acquire")
                    out_acc = T.alloc_var("int32")
                    out_acc = 0
                    for src in T.serial(WORLD_SIZE):
                        rcnt = recv_splits_offsets[src]
                        out_splits[src] = rcnt
                        out_offsets[src] = out_acc
                        out_acc = out_acc + rcnt
                    for sn in T.serial(NNODES):
                        T.wait_eq(ts_relay_flags[sn], 1, scope="sys", semantics="acquire")
                T.sync_threads()

                # Hop-2 intra-node forwarding from relay transfer_buffer into each same-node reader's fwd_buffer
                for lr in T.serial(LOCAL_WORLD_SIZE):
                    dst_rank = node_id * LOCAL_WORLD_SIZE + lr
                    for sn in T.serial(NNODES):
                        src_rank = sn * LOCAL_WORLD_SIZE + local_rank
                        fcnt = ts_relay_splits[sn * LOCAL_WORLD_SIZE + lr]
                        foff = ts_relay_offsets[sn * LOCAL_WORLD_SIZE + lr]
                        for row in T.serial(fcnt):
                            T.put_block(
                                T.address_of(transfer_buffer[sn * MAX_NUM_TOKEN + foff + row, 0]),
                                T.address_of(fwd_buffer[src_rank * MAX_NUM_TOKEN + row, 0]),
                                TOKEN_LEN_ELEM,
                                dst_pe=dst_rank,
                            )
                    T.sync_threads()
                    if tx == 0:
                        T.st(ts_fwd_flags[local_rank], 1, scope="sys", sem="release", dst_pe=dst_rank)
                    T.sync_threads()
            else:
                # Hop-1 inter-node push to destination node's relay (same local_rank) + C10 descriptors
                for tn in T.serial(NNODES):
                    tgt_relay = tn * LOCAL_WORLD_SIZE + local_rank
                    for lr in T.serial(LOCAL_WORLD_SIZE):
                        d = tn * LOCAL_WORLD_SIZE + lr
                        cnt = in_splits[d]
                        in_off = in_offsets[d]
                        pn_off = per_node_offsets[d]
                        if tx == 0:
                            T.st(ts_relay_splits[node_id * LOCAL_WORLD_SIZE + lr], cnt, scope="gpu", sem="weak", dst_pe=tgt_relay)
                            T.st(ts_relay_offsets[node_id * LOCAL_WORLD_SIZE + lr], pn_off, scope="gpu", sem="weak", dst_pe=tgt_relay)
                        for row in T.serial(cnt):
                            T.put_block(
                                T.address_of(input_buf[in_off + row, 0]),
                                T.address_of(transfer_buffer[node_id * MAX_NUM_TOKEN + pn_off + row, 0]),
                                TOKEN_LEN_ELEM,
                                dst_pe=tgt_relay,
                            )
                    T.sync_threads()
                    if tx == 0:
                        T.st(ts_relay_flags[node_id], 1, scope="sys", sem="release", dst_pe=tgt_relay)
                    T.sync_threads()

            # Intra-rank GPU-scope grid handoff GR2 (Phase 3 -> Phase 4)
            T.sync_threads()
            if tx == 0:
                T.st(ts_grid_flags[2 + pid], 1, scope="gpu", sem="release")
                T.wait_eq(ts_grid_flags[2 + (1 - pid)], 1, scope="gpu", semantics="acquire")
            T.sync_threads()

            # Phase 4: per-CTA forward acquire wait + local pull from fwd_buffer into compact output
            if tx == 0:
                T.wait_eq(ts_fwd_flags[pid], 1, scope="sys", semantics="acquire")
            T.sync_threads()
            for sn in T.serial(NNODES):
                src_rank = sn * LOCAL_WORLD_SIZE + pid
                pcnt = out_splits[src_rank]
                poff = out_offsets[src_rank]
                for row in T.serial(pcnt):
                    T.get_block(
                        T.address_of(fwd_buffer[src_rank * MAX_NUM_TOKEN + row, 0]),
                        T.address_of(output[poff + row, 0]),
                        TOKEN_LEN_ELEM,
                        rank,
                    )

            # Intra-rank GPU-scope grid handoff GR3 (Phase 4 -> Phase 5)
            T.sync_threads()
            if tx == 0:
                T.st(ts_grid_flags[4 + pid], 1, scope="gpu", sem="release")
                T.wait_eq(ts_grid_flags[4 + (1 - pid)], 1, scope="gpu", semantics="acquire")
            T.sync_threads()

            # Phase 5: system-scope all-PE completion handshake before kernel exit
            if pid == 0:
                if tx == 0:
                    for d in T.serial(WORLD_SIZE):
                        T.st(ts_comp_flags[rank], 1, scope="sys", sem="release", dst_pe=d)
                    for src in T.serial(WORLD_SIZE):
                        T.wait_eq(ts_comp_flags[src], 1, scope="sys", semantics="acquire")
                T.sync_threads()

    return main


def exclusive_scan(xs: list[int]) -> list[int]:
    out = []
    acc = 0
    for v in xs:
        out.append(acc)
        acc += v
    return out


def all_to_all_vdev_2d_offset_inter_node_python_ref(
    in_splits_per_rank: list[list[int]],
    input_per_rank: list[list[list[int]]],
    local_world_size: int,
    max_num_token: int,
    token_len_elem: int,
    has_input_off: bool = False,
    in_offsets_per_rank: list[list[int]] | None = None,
) -> dict[str, list]:
    """Pure-Python 5-phase two-hop simulation matching `all_to_all_vdev_2d_offset_inter_node`."""
    world_size = len(in_splits_per_rank)
    assert world_size > 0 and world_size % local_world_size == 0
    nnodes = world_size // local_world_size

    # Phase 1: per_node_offsets and (optionally) in_offsets
    per_node_offsets = [[0] * world_size for _ in range(world_size)]
    for r in range(world_size):
        for tn in range(nnodes):
            acc = 0
            for lr in range(local_world_size):
                d = tn * local_world_size + lr
                per_node_offsets[r][d] = acc
                acc += in_splits_per_rank[r][d]
            assert acc <= max_num_token, f"relay overflow on sender {r} -> node {tn}: {acc} > {max_num_token}"

    if has_input_off:
        assert in_offsets_per_rank is not None
        in_offsets = [list(row) for row in in_offsets_per_rank]
    else:
        in_offsets = [exclusive_scan(in_splits_per_rank[r]) for r in range(world_size)]

    # Phase 2: metadata exchange + Hop-1 push to relay
    recv_splits_offsets = [[0] * (2 * world_size) for _ in range(world_size)]
    for s in range(world_size):
        for d in range(world_size):
            recv_splits_offsets[d][s] = in_splits_per_rank[s][d]
            recv_splits_offsets[d][world_size + s] = per_node_offsets[s][d]

    ts_relay_splits = [[0] * world_size for _ in range(world_size)]
    ts_relay_offsets = [[0] * world_size for _ in range(world_size)]
    transfer_buffer = [
        [[0] * token_len_elem for _ in range(nnodes * max_num_token)]
        for _ in range(world_size)
    ]
    for s in range(world_size):
        sn = s // local_world_size
        slr = s % local_world_size
        for tn in range(nnodes):
            rl = tn * local_world_size + slr
            for lr in range(local_world_size):
                d = tn * local_world_size + lr
                cnt = in_splits_per_rank[s][d]
                in_off = in_offsets[s][d]
                pn_off = per_node_offsets[s][d]
                ts_relay_splits[rl][sn * local_world_size + lr] = cnt
                ts_relay_offsets[rl][sn * local_world_size + lr] = pn_off
                for row in range(cnt):
                    transfer_buffer[rl][sn * max_num_token + pn_off + row] = list(
                        input_per_rank[s][in_off + row]
                    )

    # Phase 3: output metadata scan + Hop-2 intra-node forwarding
    out_splits = [recv_splits_offsets[r][:world_size] for r in range(world_size)]
    out_offsets = [exclusive_scan(out_splits[r]) for r in range(world_size)]

    fwd_buffer = [
        [[0] * token_len_elem for _ in range(world_size * max_num_token)]
        for _ in range(world_size)
    ]
    for rl in range(world_size):
        rn = rl // local_world_size
        rlr = rl % local_world_size
        for lr in range(local_world_size):
            d = rn * local_world_size + lr
            for sn in range(nnodes):
                src_rank = sn * local_world_size + rlr
                fcnt = ts_relay_splits[rl][sn * local_world_size + lr]
                foff = ts_relay_offsets[rl][sn * local_world_size + lr]
                for row in range(fcnt):
                    fwd_buffer[d][src_rank * max_num_token + row] = list(
                        transfer_buffer[rl][sn * max_num_token + foff + row]
                    )

    # Phase 4: per-CTA local pull from fwd_buffer into compact output
    output = []
    for d in range(world_size):
        total_recv = sum(out_splits[d])
        out_d = [[0] * token_len_elem for _ in range(total_recv)]
        for src_rank in range(world_size):
            pcnt = out_splits[d][src_rank]
            poff = out_offsets[d][src_rank]
            for row in range(pcnt):
                out_d[poff + row] = list(fwd_buffer[d][src_rank * max_num_token + row])
        output.append(out_d)

    return {
        "in_offsets": in_offsets,
        "per_node_offsets": per_node_offsets,
        "recv_splits_offsets": recv_splits_offsets,
        "out_splits": out_splits,
        "out_offsets": out_offsets,
        "transfer_buffer": transfer_buffer,
        "fwd_buffer": fwd_buffer,
        "output": output,
    }


# Concrete 2-node x 2-local-rank (4 PEs) asymmetric fixture matching Negative.lean / Check.lean.
# Exercises cross-node routing (0 -> 3 via relay 2, 2 -> 1 via relay 0), same-node routing,
# and zero-length splits.
INTER_NODE_2X2_FIXTURE = {
    "world_size": 4,
    "local_world_size": 2,
    "max_num_token": 3,
    "token_len_elem": 2,
    "in_splits": [
        [1, 0, 1, 1],  # rank 0 (n0, lr0): total 3 (node0=1, node1=2)
        [0, 1, 1, 0],  # rank 1 (n0, lr1): total 2 (node0=1, node1=1)
        [1, 1, 0, 1],  # rank 2 (n1, lr0): total 3 (node0=2, node1=1)
        [1, 0, 1, 1],  # rank 3 (n1, lr1): total 3 (node0=1, node1=2)
    ],
    "input": [
        [[10, 11], [12, 13], [14, 15]],  # rank 0: 3 rows
        [[20, 21], [22, 23]],            # rank 1: 2 rows
        [[30, 31], [32, 33], [34, 35]],  # rank 2: 3 rows
        [[40, 41], [42, 43], [44, 45]],  # rank 3: 3 rows
    ],
    "expected": {
        "in_offsets": [
            [0, 1, 1, 2],
            [0, 0, 1, 2],
            [0, 1, 2, 2],
            [0, 1, 1, 2],
        ],
        "per_node_offsets": [
            [0, 1, 0, 1],
            [0, 0, 0, 1],
            [0, 1, 0, 0],
            [0, 1, 0, 1],
        ],
        "out_splits": [
            [1, 0, 1, 1],  # rank 0 receives 3 rows: from 0, 2, 3
            [0, 1, 1, 0],  # rank 1 receives 2 rows: from 1, 2
            [1, 1, 0, 1],  # rank 2 receives 3 rows: from 0, 1, 3
            [1, 0, 1, 1],  # rank 3 receives 3 rows: from 0, 2, 3
        ],
        "out_offsets": [
            [0, 1, 1, 2],
            [0, 0, 1, 2],
            [0, 1, 2, 2],
            [0, 1, 1, 2],
        ],
        "output": [
            [[10, 11], [30, 31], [40, 41]],  # rank 0
            [[20, 21], [32, 33]],            # rank 1
            [[12, 13], [22, 23], [42, 43]],  # rank 2
            [[14, 15], [34, 35], [44, 45]],  # rank 3
        ],
    },
}


if __name__ == "__main__":
    f = INTER_NODE_2X2_FIXTURE
    res_false = all_to_all_vdev_2d_offset_inter_node_python_ref(
        f["in_splits"], f["input"], f["local_world_size"], f["max_num_token"], f["token_len_elem"],
        has_input_off=False,
    )
    res_true = all_to_all_vdev_2d_offset_inter_node_python_ref(
        f["in_splits"], f["input"], f["local_world_size"], f["max_num_token"], f["token_len_elem"],
        has_input_off=True, in_offsets_per_rank=f["expected"]["in_offsets"],
    )
    for key, val in f["expected"].items():
        assert res_false[key] == val, f"has_input_off=False mismatch on {key}: {res_false[key]} != {val}"
        assert res_true[key] == val, f"has_input_off=True mismatch on {key}: {res_true[key]} != {val}"
    print("all_to_all_vdev_2d_offset_inter_node.py: 2x2 fixture ok (both has_input_off routes)")
