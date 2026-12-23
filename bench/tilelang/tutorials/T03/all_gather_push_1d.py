"""TileScale port of Tutorial 03 (K3): Intra-Node 1D Push AllGather (#2587).

Authored project kernel targeting the pinned TileScale API
(`tile-ai/tilescale@71e71457d40ed6e6a2dad297936bfdbff21d104b`, inventoried in
`documents/dist/TileScaleSubset.md` and `documents/dist/PrimitiveSources.md` §§5.5-5.6).
This port does not target the DeepEP v1 pin `9ba8a605`, where `T.wait_eq` lacks
`scope`/`semantics` keyword arguments.

Scope note (E-TS1): TileScale `71e71457` provides single-node multi-GPU CUDA IPC/VMM peer
primitives; physical multi-node execution and NVSHMEM are outside TileScale scope. This port
covers the intra-node 1D push all-gather protocol of `bench/dist/tutorials/T03/03-inter-node-allgather-fixed.py`
(`all_gather_push_1d_kernel`), preserving its repaired host preconditions:
- `symm_flag` has length `WORLD_SIZE` per double-buffer bank and is zero-initialized before
  the first round (avoiding the original `(1,)` out-of-bounds allocation).
- `WORLD_SIZE <= THREADS` so the waiting CTA (`pid == rank`) assigns one thread `tx` to each
  remote peer `tx != rank`.
- Each sender CTA (`pid != rank`) transfers `ELEMS_PER_RANK` elements from local `symm_buf[rank, 0]`
  to peer `pid`'s `symm_buf[rank, 0]` via `T.put_block`, executes `T.sync_threads()`, and has
  thread 0 release `symm_flag[rank] = SIGNAL_VALUE` on `dst_pe=pid` at system scope.
- Waiting CTA (`pid == rank`) waits with system-scope acquire on local `symm_flag[tx] == SIGNAL_VALUE`
  for every `tx < WORLD_SIZE and tx != rank`, then executes `T.sync_threads()`.

TileScale 71e71457 conventions enforced here:
- `T.put_block(T.address_of(src), T.address_of(dst), ELEMS_PER_RANK, dst_pe=pid)` takes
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
def all_gather_push_1d_kernel(
    WORLD_SIZE,
    ELEMS_PER_RANK,
    SIGNAL_VALUE=11,
    THREADS=128,
    dtype="int8",
):
    @T.prim_func
    def main(
        symm_buf: T.Tensor((WORLD_SIZE, ELEMS_PER_RANK), dtype),
        symm_flag: T.Tensor((WORLD_SIZE,), "int32"),
    ):
        with T.Kernel(WORLD_SIZE, threads=THREADS) as pid:
            rank = T.get_rank()
            tx = T.get_thread_binding(0)
            if pid == rank:
                if tx < WORLD_SIZE and tx != rank:
                    T.wait_eq(
                        symm_flag[tx],
                        SIGNAL_VALUE,
                        scope="sys",
                        semantics="acquire",
                    )
                T.sync_threads()
            else:
                T.put_block(
                    T.address_of(symm_buf[rank, 0]),
                    T.address_of(symm_buf[rank, 0]),
                    ELEMS_PER_RANK,
                    dst_pe=pid,
                )
                T.sync_threads()
                if tx == 0:
                    T.st(
                        symm_flag[rank],
                        SIGNAL_VALUE,
                        scope="sys",
                        sem="release",
                        dst_pe=pid,
                    )

    return main


def reference_all_gather_push_1d(local_segments, signal_value=11):
    """Pure-Python reference matching the 1D push all-gather protocol."""
    world_size = len(local_segments)
    if world_size == 0:
        raise ValueError("world_size must be positive")
    elems = len(local_segments[0])
    buffers = [[[-1] * elems for _ in range(world_size)] for _ in range(world_size)]
    flags = [[0] * world_size for _ in range(world_size)]
    for rank in range(world_size):
        buffers[rank][rank] = list(local_segments[rank])

    # Sender CTAs (pid != rank) push local segment and release peer flag.
    for rank in range(world_size):
        for pid in range(world_size):
            if pid != rank:
                buffers[pid][rank] = list(buffers[rank][rank])
                flags[pid][rank] = signal_value

    # Waiting CTA (pid == rank) observes every remote peer flag == signal_value.
    for rank in range(world_size):
        for peer in range(world_size):
            if peer != rank and flags[rank][peer] != signal_value:
                raise RuntimeError(f"rank {rank} missing signal from peer {peer}")

    return dict(buffers=buffers, flags=flags)
