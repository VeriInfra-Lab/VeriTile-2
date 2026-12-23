"""TileScale port of Tutorial 03 (K4): 2D Push-Relay AllGather (intra-node / logical-node, #2587).

Authored project kernel targeting the pinned TileScale API
(`tile-ai/tilescale@71e71457d40ed6e6a2dad297936bfdbff21d104b`, inventoried in
`documents/dist/TileScaleSubset.md` and `documents/dist/PrimitiveSources.md` §§5.5-5.6).
This port does not target the DeepEP v1 pin `9ba8a605`, where `T.wait_eq` lacks
`scope`/`semantics` keyword arguments.

Scope note (E-TS1): TileScale `71e71457` provides single-node multi-GPU CUDA IPC/VMM peer
primitives; physical multi-node RDMA/NVSHMEM execution is outside TileScale scope. This port
implements the complete 2D push-relay algorithm of `bench/dist/tutorials/T03/03-inter-node-allgather-fixed.py`
(`all_gather_push_2d_kernel`) over intra-node GPUs organized into `NNODES` logical nodes of
`LOCAL_WORLD_SIZE = WORLD_SIZE // NNODES` ranks each (e.g., `NNODES=1` pure intra-node or
`NNODES=2, LOCAL_WORLD_SIZE=2` logical-node 2D topology on 4 GPUs, matching `K4Grid.lean`):
- `symm_flag` has length `WORLD_SIZE` per double-buffer bank and is zero-initialized before
  the first round, with `WORLD_SIZE <= THREADS` and `WORLD_SIZE % NNODES == 0`.
- Hop 1 (`peer_local_rank == local_rank` and `pid != rank`): pushes local segment `rank`
  to `peer = peer_node_id * LOCAL_WORLD_SIZE + local_rank`, joins via `T.sync_threads()`,
  and releases `symm_flag[rank] = SIGNAL_VALUE` on `dst_pe=peer` at system scope.
- Hop 2 (`peer_local_rank != local_rank`): targets `peer = node_id * LOCAL_WORLD_SIZE + peer_local_rank`
  and `segment = peer_node_id * LOCAL_WORLD_SIZE + local_rank`. When `peer_node_id != node_id`,
  thread 0 first waits with system-scope acquire on local `symm_flag[segment] == SIGNAL_VALUE`
  (published by Hop 1) and joins via `T.sync_threads()`. The CTA then pushes `symm_buf[segment, 0]`
  to `dst_pe=peer`, joins via `T.sync_threads()`, and releases `symm_flag[segment] = SIGNAL_VALUE`
  on `dst_pe=peer` at system scope.
- Waiting CTA (`pid == rank`): waits with system-scope acquire on local `symm_flag[tx] == SIGNAL_VALUE`
  for every `tx < WORLD_SIZE and tx != rank`, then executes `T.sync_threads()`.

TileScale 71e71457 conventions enforced here:
- `T.put_block(T.address_of(src), T.address_of(dst), ELEMS_PER_RANK, dst_pe=peer)` takes
  src first, dst second, and compile-time constant element count `ELEMS_PER_RANK`.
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
def all_gather_push_2d_kernel(
    NNODES,
    WORLD_SIZE,
    ELEMS_PER_RANK,
    SIGNAL_VALUE=11,
    THREADS=128,
    dtype="int8",
):
    LOCAL_WORLD_SIZE = WORLD_SIZE // NNODES

    @T.prim_func
    def main(
        symm_buf: T.Tensor((WORLD_SIZE, ELEMS_PER_RANK), dtype),
        symm_flag: T.Tensor((WORLD_SIZE,), "int32"),
    ):
        with T.Kernel(WORLD_SIZE, threads=THREADS) as pid:
            rank = T.get_rank()
            tx = T.get_thread_binding(0)
            node_id = rank // LOCAL_WORLD_SIZE
            local_rank = rank % LOCAL_WORLD_SIZE
            peer_node_id = pid // LOCAL_WORLD_SIZE
            peer_local_rank = pid % LOCAL_WORLD_SIZE

            if peer_local_rank == local_rank:
                if pid != rank:
                    peer = peer_node_id * LOCAL_WORLD_SIZE + local_rank
                    T.put_block(
                        T.address_of(symm_buf[rank, 0]),
                        T.address_of(symm_buf[rank, 0]),
                        ELEMS_PER_RANK,
                        dst_pe=peer,
                    )
                    T.sync_threads()
                    if tx == 0:
                        T.st(
                            symm_flag[rank],
                            SIGNAL_VALUE,
                            scope="sys",
                            sem="release",
                            dst_pe=peer,
                        )
                else:
                    if tx < WORLD_SIZE and tx != rank:
                        T.wait_eq(
                            symm_flag[tx],
                            SIGNAL_VALUE,
                            scope="sys",
                            semantics="acquire",
                        )
                    T.sync_threads()
            else:
                peer = node_id * LOCAL_WORLD_SIZE + peer_local_rank
                segment = peer_node_id * LOCAL_WORLD_SIZE + local_rank
                if peer_node_id != node_id:
                    if tx == 0:
                        T.wait_eq(
                            symm_flag[segment],
                            SIGNAL_VALUE,
                            scope="sys",
                            semantics="acquire",
                        )
                    T.sync_threads()
                T.put_block(
                    T.address_of(symm_buf[segment, 0]),
                    T.address_of(symm_buf[segment, 0]),
                    ELEMS_PER_RANK,
                    dst_pe=peer,
                )
                T.sync_threads()
                if tx == 0:
                    T.st(
                        symm_flag[segment],
                        SIGNAL_VALUE,
                        scope="sys",
                        sem="release",
                        dst_pe=peer,
                    )

    return main


def reference_all_gather_push_2d(local_segments, nnodes, signal_value=11):
    """Pure-Python reference matching the 2D push-relay all-gather protocol."""
    world_size = len(local_segments)
    if world_size == 0 or nnodes <= 0 or world_size % nnodes != 0:
        raise ValueError(f"invalid world_size={world_size}, nnodes={nnodes}")
    local_world_size = world_size // nnodes
    elems = len(local_segments[0])
    buffers = [[[-1] * elems for _ in range(world_size)] for _ in range(world_size)]
    flags = [[0] * world_size for _ in range(world_size)]
    for rank in range(world_size):
        buffers[rank][rank] = list(local_segments[rank])

    # Hop 1: cross-logical-node pushes (peer_local_rank == local_rank, pid != rank).
    for rank in range(world_size):
        local_rank = rank % local_world_size
        for pid in range(world_size):
            peer_node_id = pid // local_world_size
            peer_local_rank = pid % local_world_size
            if peer_local_rank == local_rank and pid != rank:
                peer = peer_node_id * local_world_size + local_rank
                buffers[peer][rank] = list(buffers[rank][rank])
                flags[peer][rank] = signal_value

    # Hop 2: intra-logical-node pushes and relays (peer_local_rank != local_rank).
    for rank in range(world_size):
        node_id = rank // local_world_size
        local_rank = rank % local_world_size
        for pid in range(world_size):
            peer_node_id = pid // local_world_size
            peer_local_rank = pid % local_world_size
            if peer_local_rank != local_rank:
                peer = node_id * local_world_size + peer_local_rank
                segment = peer_node_id * local_world_size + local_rank
                if peer_node_id != node_id and flags[rank][segment] != signal_value:
                    raise RuntimeError(f"rank {rank} relay missing hop-1 signal for segment {segment}")
                buffers[peer][segment] = list(buffers[rank][segment])
                flags[peer][segment] = signal_value

    # Waiting CTA (pid == rank) observes every remote peer flag == signal_value.
    for rank in range(world_size):
        for peer in range(world_size):
            if peer != rank and flags[rank][peer] != signal_value:
                raise RuntimeError(f"rank {rank} missing final signal from peer {peer}")

    return dict(buffers=buffers, flags=flags)
