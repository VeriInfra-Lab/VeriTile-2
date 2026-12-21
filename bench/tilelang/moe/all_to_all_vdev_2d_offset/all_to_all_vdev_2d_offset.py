"""TileScale implementation of variable-size 2D-offset all-to-all (K-M.19, #284).

Data-flow port of Triton-distributed D2 (`bench/dist/moe/all_to_all_vdev_2d_offset/`,
repaired two-loop `cw` variant `all_to_all_vdev_2d_offset_fixed.py`) onto the pinned
TileScale API (`tile-ai/tilescale@71e71457d40ed6e6a2dad297936bfdbff21d104b`).

Four-phase protocol:
  Phase 1 (CTA 0): exclusive prefix scan of local outgoing split counts
    `in_splits` into outgoing row offsets `in_offsets` (when `not has_input_off`).
  Phase 2 (CTA 0): cross-rank split and source-offset transpose exchange into
    symmetric peer buffers via plain peer-remapped `T.st`, followed by an
    explicit CTA barrier (`T.sync_threads`) and a system-scope release/acquire
    flag handshake (`T.st(..., scope="sys", sem="release", dst_pe=peer)` +
    `T.wait_eq(..., scope="sys", semantics="acquire")`). This avoids
    `T.barrier_blocks` (E-TS19: no acquire on exit) and preserves CTA handoff
    before remote publication.
  Phase 3 (CTA 0 + grid handoff): local exclusive prefix scan of received
    `out_splits` into `local_split_offset` (supporting flat `major_align <= 1`
    and per-row aligned `major_align > 1`), followed by a local GPU-scope grid
    barrier (`T.atom_add` release + `T.wait_eq` acquire) across all CTAs.
  Phase 4 (All CTAs): repaired `cw` two-loop payload transfer — Loop 1 pulls
    each non-empty variable-length row slice in round-robin task order via
    `T.get_block`; an unconditional local GPU-scope grid barrier separates
    Loop 1 from Loop 2, which writes `local_split_offset` back into
    `source_offset`; finally CTA 0 executes an explicit system-scope completion
    handshake (`comp_flags`) so remote `send_data` remains live until all pulls
    finish and post-kernel reads observe all transferred rows.

TileScale admission (#1606) is owner-deferred; `Kernels.lean` and `Contract.lean`
provide a hand-written Lean transcription checked against this source by
`check_sources.py`. This file also defines a dependency-free pure-Python
reference (`all_to_all_vdev_2d_offset_python_ref`) and the concrete asymmetric
two-rank fixture (`TWO_RANK_FIXTURE`).
"""
# Eager annotations required for TileScale @T.prim_func T.Tensor parameter resolution (no PEP 563).

try:
    import tilelang
    import tilelang.language as T
except ImportError:  # Allow dependency-free reference/AST inspection without TileScale installed.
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
def all_to_all_vdev_2d_offset_kernel(
    world_size: int,
    num_experts_per_rank: int,
    token_stride: int,
    max_tokens: int,
    rank_in_row: bool = True,
    has_input_off: bool = False,
    major_align: int = 1,
    num_ctas: int = 2,
    threads: int = 128,
    dtype: str = "bfloat16",
):
    nsplits = world_size * num_experts_per_rank
    M = world_size if rank_in_row else num_experts_per_rank
    N = num_experts_per_rank if rank_in_row else world_size

    @T.prim_func
    def main(
        in_splits: T.Tensor((nsplits,), "int32"),
        in_offsets: T.Tensor((nsplits,), "int32"),
        out_splits: T.Tensor((nsplits,), "int32"),
        source_offset: T.Tensor((nsplits,), "int32"),
        local_split_offset: T.Tensor((nsplits,), "int32"),
        meta_flags: T.Tensor((world_size,), "int32"),
        comp_flags: T.Tensor((world_size,), "int32"),
        grid_barrier: T.Tensor((2,), "uint32"),
        send_data: T.Tensor((max_tokens, token_stride), dtype),
        recv_data: T.Tensor((max_tokens, token_stride), dtype),
    ):
        with T.Kernel(num_ctas, threads=threads) as pid:
            rank = T.get_rank()
            num_ranks = T.get_num_ranks()
            tx = T.get_thread_binding(0)

            # Phase 1: outgoing prefix scan (CTA 0)
            if pid == 0:
                if not has_input_off:
                    if tx == 0:
                        running = T.alloc_var("int32")
                        running = 0
                        for k in T.serial(nsplits):
                            in_offsets[k] = running
                            running = running + in_splits[k]
                    T.sync_threads()

                # Phase 2: cross-rank split and source-offset transpose exchange
                iters = (nsplits + threads - 1) // threads
                for step in T.serial(iters):
                    idx = step * threads + tx
                    if idx < nsplits:
                        if rank_in_row:
                            peer_off = idx // num_experts_per_rank
                            peer = (rank + peer_off) % num_ranks
                            e = idx % num_experts_per_rank
                            dst_offset = e * num_ranks + rank
                            ld_idx = peer * num_experts_per_rank + e
                        else:
                            peer = idx % num_ranks
                            e = idx // num_ranks
                            dst_offset = rank * num_experts_per_rank + e
                            ld_idx = idx
                        split_val = in_splits[ld_idx]
                        offset_val = in_offsets[ld_idx]
                        T.st(out_splits[dst_offset], split_val, scope="gpu", sem="weak", dst_pe=peer)
                        T.st(source_offset[dst_offset], offset_val, scope="gpu", sem="weak", dst_pe=peer)

                # Explicit CTA handoff before system-scope metadata publication (avoids T.barrier_blocks E-TS19)
                T.sync_threads()
                for peer in T.serial(world_size):
                    if tx == peer:
                        T.st(meta_flags[rank], 1, scope="sys", sem="release", dst_pe=peer)
                for peer in T.serial(world_size):
                    if tx == peer:
                        T.wait_eq(meta_flags[peer], 1, scope="sys", semantics="acquire")
                T.sync_threads()

                # Phase 3: local prefix scan of received incoming splits (flat or row-aligned)
                if tx == 0:
                    acc = T.alloc_var("int32")
                    acc = 0
                    if major_align <= 1:
                        for k in T.serial(nsplits):
                            local_split_offset[k] = acc
                            acc = acc + out_splits[k]
                    else:
                        for row_idx in T.serial(N):
                            for col_idx in T.serial(M):
                                flat_k = row_idx * M + col_idx
                                local_split_offset[flat_k] = acc
                                acc = acc + out_splits[flat_k]
                            aligned_end = ((acc + major_align - 1) // major_align) * major_align
                            acc = T.max(aligned_end, major_align)
                T.sync_threads()

            # Local GPU-scope grid handoff so all CTAs observe local_split_offset (Phase 3 -> Phase 4)
            T.sync_threads()
            if tx == 0:
                T.atom_add(grid_barrier[0], 1, scope="gpu", sem="release")
                T.wait_eq(grid_barrier[0], num_ctas, scope="gpu", semantics="acquire")
            T.sync_threads()

            # Phase 4, Loop 1: variable-size 2D payload pull in round-robin task order
            rr_shift = rank if rank_in_row else rank * num_experts_per_rank
            task_iters = (nsplits + num_ctas - 1) // num_ctas
            for step in T.serial(task_iters):
                idx = pid + step * num_ctas
                if idx < nsplits:
                    task_id = (idx + rr_shift) % nsplits
                    split_cnt = out_splits[task_id]
                    src_row = source_offset[task_id]
                    dst_row = local_split_offset[task_id]
                    peer = task_id % M if rank_in_row else task_id // M
                    if split_cnt > 0:
                        for j in T.serial(split_cnt):
                            T.get_block(
                                T.address_of(send_data[src_row + j, 0]),
                                T.address_of(recv_data[dst_row + j, 0]),
                                token_stride,
                                peer,
                            )

            # Unconditional local GPU-scope grid barrier separating Loop 1 from cw writeback Loop 2
            T.sync_threads()
            if tx == 0:
                T.atom_add(grid_barrier[1], 1, scope="gpu", sem="release")
                T.wait_eq(grid_barrier[1], num_ctas, scope="gpu", semantics="acquire")
            T.sync_threads()

            # Phase 4, Loop 2 (cw repair): write back local_split_offset into source_offset
            for step in T.serial(task_iters):
                idx = pid + step * num_ctas
                if idx < nsplits:
                    task_id = (idx + rr_shift) % nsplits
                    if tx == 0:
                        source_offset[task_id] = local_split_offset[task_id]

            # Explicit system-scope completion handshake before kernel exit / buffer reuse
            T.sync_threads()
            if pid == 0:
                for peer in T.serial(world_size):
                    if tx == peer:
                        T.st(comp_flags[rank], 1, scope="sys", sem="release", dst_pe=peer)
                for peer in T.serial(world_size):
                    if tx == peer:
                        T.wait_eq(comp_flags[peer], 1, scope="sys", semantics="acquire")
                T.sync_threads()

    return main


def exclusive_prefix_scan_ref(splits: list[int], major: int, minor: int, major_align: int = 1) -> list[int]:
    """Reference for Phase 1 / Phase 3 exclusive prefix scan (flat or per-row aligned)."""
    nsplits = major * minor
    assert len(splits) == nsplits
    out = [0] * nsplits
    acc = 0
    if major_align <= 1:
        for k in range(nsplits):
            out[k] = acc
            acc += splits[k]
    else:
        for r in range(major):
            for c in range(minor):
                k = r * minor + c
                out[k] = acc
                acc += splits[k]
            aligned = ((acc + major_align - 1) // major_align) * major_align
            acc = max(aligned, major_align)
    return out


def all_to_all_vdev_2d_offset_python_ref(
    in_splits_per_rank: list[list[int]],
    send_data_per_rank: list[list[list[int]]],
    num_experts_per_rank: int,
    token_stride: int,
    rank_in_row: bool = True,
    has_input_off: bool = False,
    in_offsets_per_rank: list[list[int]] | None = None,
    major_align: int = 1,
) -> dict[str, list]:
    """Dependency-free pure-Python reference matching all four phases of D2 / TileScale."""
    world_size = len(in_splits_per_rank)
    nsplits = world_size * num_experts_per_rank
    M = world_size if rank_in_row else num_experts_per_rank
    N = num_experts_per_rank if rank_in_row else world_size

    # Phase 1: outgoing offsets
    if has_input_off:
        assert in_offsets_per_rank is not None
        in_offsets = [list(row) for row in in_offsets_per_rank]
    else:
        in_offsets = [
            exclusive_prefix_scan_ref(in_splits_per_rank[r], M, N, major_align=1)
            for r in range(world_size)
        ]

    # Phase 2: cross-rank split and source-offset transpose exchange
    out_splits = [[0] * nsplits for _ in range(world_size)]
    source_offset = [[0] * nsplits for _ in range(world_size)]
    for rank in range(world_size):
        for idx in range(nsplits):
            if rank_in_row:
                peer_off = idx // num_experts_per_rank
                peer = (rank + peer_off) % world_size
                e = idx % num_experts_per_rank
                dst_offset = e * world_size + rank
                ld_idx = peer * num_experts_per_rank + e
            else:
                peer = idx % world_size
                e = idx // world_size
                dst_offset = rank * num_experts_per_rank + e
                ld_idx = idx
            out_splits[peer][dst_offset] = in_splits_per_rank[rank][ld_idx]
            source_offset[peer][dst_offset] = in_offsets[rank][ld_idx]

    # Phase 3: local prefix scan of received splits (transposed shape N x M)
    local_split_offset = [
        exclusive_prefix_scan_ref(out_splits[r], N, M, major_align=major_align)
        for r in range(world_size)
    ]

    # Phase 4: variable-size 2D payload pull + cw writeback
    recv_data: list[list[list[int]]] = []
    source_offset_after_wb = [list(row) for row in source_offset]
    for rank in range(world_size):
        max_row = 0
        for task_id in range(nsplits):
            end_row = local_split_offset[rank][task_id] + out_splits[rank][task_id]
            if end_row > max_row:
                max_row = end_row
        dst_buf = [[0] * token_stride for _ in range(max_row)]
        rr_shift = rank if rank_in_row else rank * num_experts_per_rank
        for idx in range(nsplits):
            task_id = (idx + rr_shift) % nsplits
            cnt = out_splits[rank][task_id]
            src_row = source_offset[rank][task_id]
            dst_row = local_split_offset[rank][task_id]
            peer = task_id % M if rank_in_row else task_id // M
            for j in range(cnt):
                dst_buf[dst_row + j] = list(send_data_per_rank[peer][src_row + j])
        for idx in range(nsplits):
            task_id = (idx + rr_shift) % nsplits
            source_offset_after_wb[rank][task_id] = local_split_offset[rank][task_id]
        recv_data.append(dst_buf)

    return {
        "in_offsets": in_offsets,
        "out_splits": out_splits,
        "source_offset_pre_wb": source_offset,
        "local_split_offset": local_split_offset,
        "source_offset_post_wb": source_offset_after_wb,
        "recv_data": recv_data,
    }


# Asymmetric variable-size two-rank fixture (2 ranks x 2 experts/rank, token_stride=2).
# Exercises non-uniform splits, zero-length splits on both ranks, and exact BF16 integers.
TWO_RANK_FIXTURE = {
    "world_size": 2,
    "num_experts_per_rank": 2,
    "token_stride": 2,
    "rank_in_row": True,
    "has_input_off": False,
    "major_align": 1,
    "in_splits": [
        [1, 2, 0, 1],  # rank 0 sends 1->(d0,e0), 2->(d0,e1), 0->(d1,e0), 1->(d1,e1) (total 4)
        [2, 0, 1, 1],  # rank 1 sends 2->(d0,e0), 0->(d0,e1), 1->(d1,e0), 1->(d1,e1) (total 4)
    ],
    "send_data": [
        [[11, 12], [21, 22], [23, 24], [31, 32]],  # rank 0: 4 token rows
        [[51, 52], [53, 54], [61, 62], [71, 72]],  # rank 1: 4 token rows
    ],
    "expected": {
        "in_offsets": [
            [0, 1, 3, 3],
            [0, 2, 2, 3],
        ],
        "out_splits": [
            [1, 2, 2, 0],  # rank 0 receives 5 tokens total
            [0, 1, 1, 1],  # rank 1 receives 3 tokens total
        ],
        "source_offset_pre_wb": [
            [0, 0, 1, 2],
            [3, 2, 3, 3],
        ],
        "local_split_offset": [
            [0, 1, 3, 5],
            [0, 0, 1, 2],
        ],
        "source_offset_post_wb": [
            [0, 1, 3, 5],
            [0, 0, 1, 2],
        ],
        "recv_data": [
            [[11, 12], [51, 52], [53, 54], [21, 22], [23, 24]],  # rank 0: 5 rows
            [[61, 62], [31, 32], [71, 72]],                      # rank 1: 3 rows
        ],
    },
    "expected_aligned_4": {
        "local_split_offset": [
            [0, 1, 4, 6],
            [0, 0, 4, 5],
        ],
    },
}


if __name__ == "__main__":
    got = all_to_all_vdev_2d_offset_python_ref(
        TWO_RANK_FIXTURE["in_splits"],
        TWO_RANK_FIXTURE["send_data"],
        TWO_RANK_FIXTURE["num_experts_per_rank"],
        TWO_RANK_FIXTURE["token_stride"],
        rank_in_row=TWO_RANK_FIXTURE["rank_in_row"],
        has_input_off=TWO_RANK_FIXTURE["has_input_off"],
        major_align=TWO_RANK_FIXTURE["major_align"],
    )
    assert got == TWO_RANK_FIXTURE["expected"], f"mismatch:\n{got}\n!=\n{TWO_RANK_FIXTURE['expected']}"
    got_aligned = all_to_all_vdev_2d_offset_python_ref(
        TWO_RANK_FIXTURE["in_splits"],
        TWO_RANK_FIXTURE["send_data"],
        TWO_RANK_FIXTURE["num_experts_per_rank"],
        TWO_RANK_FIXTURE["token_stride"],
        rank_in_row=TWO_RANK_FIXTURE["rank_in_row"],
        has_input_off=TWO_RANK_FIXTURE["has_input_off"],
        major_align=4,
    )
    assert got_aligned["local_split_offset"] == TWO_RANK_FIXTURE["expected_aligned_4"]["local_split_offset"]
    print("all_to_all_vdev_2d_offset.py: two-rank reference fixture ok (align=1 and align=4)")
