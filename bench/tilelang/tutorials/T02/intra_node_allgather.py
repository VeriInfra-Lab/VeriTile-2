"""TileScale port of Tutorial 02: Intra-Node AllGather (K2, #2587).

Authored project kernel targeting the pinned TileScale API
(`tile-ai/tilescale@71e71457d40ed6e6a2dad297936bfdbff21d104b`, inventoried in
`documents/dist/TileScaleSubset.md` and `documents/dist/PrimitiveSources.md` §§5.5-5.6).
This port does not target the DeepEP v1 pin `9ba8a605`, where `T.wait_eq` lacks
`scope`/`semantics` keyword arguments.

Algorithm and synchronization mirror the repaired Triton-distributed T02 device push phase
(`bench/dist/tutorials/T02/02-intra-node-allgather-fixed.py`,
`nvshmem_device_producer_all_gather_2d_put_block_kernel`):
- Host copies `local_data` (`(M_PER_RANK, N)`) into `ag_buffer[rank * M_PER_RANK : (rank + 1) * M_PER_RANK, :]`,
  clears `signal_buffer`, sets `signal_buffer[rank] = SIGNAL_TARGET` (repaired self-ready flag),
  and runs a host barrier before launching the device push kernel with `DISPATCH_BLOCK_NUM = WORLD_SIZE - 1`.
- Grid has `WORLD_SIZE` CTAs; only CTAs with `pid < DISPATCH_BLOCK_NUM` dispatch a remote push
  to `peer = (rank + pid + 1) % world_size` (excluding self-transfer when `DISPATCH_BLOCK_NUM = WORLD_SIZE - 1`):
    1. Block copies `M_PER_RANK * N` elements from local `ag_buffer[rank * M_PER_RANK, 0]` to remote
       `ag_buffer[rank * M_PER_RANK, 0]` on `dst_pe=peer` via `T.put_block`.
    2. `T.sync_threads()` joins all CTA threads before publication.
    3. Thread 0 sets `signal_buffer[rank] = SIGNAL_TARGET` on `dst_pe=peer` with system-scope release
       (`T.st(signal_buffer[rank], SIGNAL_TARGET, scope="sys", sem="release", dst_pe=peer)`).
- After launch, the host runs a collective barrier (or a downstream consumer acquires `signal_buffer[src]`).

TileScale 71e71457 conventions enforced here:
- `T.put_block(T.address_of(src), T.address_of(dst), M_PER_RANK * N, dst_pe=peer)` takes
  src first, dst second, and compile-time constant element count `M_PER_RANK * N`.
- `T.st` takes the indexed buffer element directly (no outer `T.address_of`) with explicit `dst_pe=peer`.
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
def all_gather_2d_put_block_kernel(
    WORLD_SIZE,
    M_PER_RANK,
    N,
    DISPATCH_BLOCK_NUM,
    SIGNAL_TARGET=1,
    THREADS=128,
    dtype="float16",
):
    @T.prim_func
    def main(
        ag_buffer: T.Tensor((WORLD_SIZE * M_PER_RANK, N), dtype),
        signal_buffer: T.Tensor((WORLD_SIZE,), "int32"),
    ):
        with T.Kernel(WORLD_SIZE, threads=THREADS) as pid:
            rank = T.get_rank()
            world_size = T.get_num_ranks()
            tx = T.get_thread_binding(0)
            if pid < DISPATCH_BLOCK_NUM:
                peer = (rank + pid + 1) % world_size
                T.put_block(
                    T.address_of(ag_buffer[rank * M_PER_RANK, 0]),
                    T.address_of(ag_buffer[rank * M_PER_RANK, 0]),
                    M_PER_RANK * N,
                    dst_pe=peer,
                )
                T.sync_threads()
                if tx == 0:
                    T.st(
                        signal_buffer[rank],
                        SIGNAL_TARGET,
                        scope="sys",
                        sem="release",
                        dst_pe=peer,
                    )

    return main


def reference_intra_node_allgather(local_slices, dispatch_block_num=None, signal_target=1):
    """Pure-Python reference matching repaired T02 (DISPATCH_BLOCK_NUM = WORLD_SIZE - 1)."""
    world_size = len(local_slices)
    if world_size == 0:
        raise ValueError("world_size must be positive")
    m_per_rank = len(local_slices[0])
    n_cols = len(local_slices[0][0]) if m_per_rank > 0 else 0
    if dispatch_block_num is None:
        dispatch_block_num = world_size - 1
    if dispatch_block_num < 0 or dispatch_block_num > world_size:
        raise ValueError(f"invalid dispatch_block_num={dispatch_block_num}")

    ag_buffers = [[[-1] * n_cols for _ in range(world_size * m_per_rank)] for _ in range(world_size)]
    signals = [[0] * world_size for _ in range(world_size)]
    for rank in range(world_size):
        for r in range(m_per_rank):
            ag_buffers[rank][rank * m_per_rank + r] = list(local_slices[rank][r])
        signals[rank][rank] = signal_target

    self_puts = 0
    for rank in range(world_size):
        for pid in range(dispatch_block_num):
            peer = (rank + pid + 1) % world_size
            if peer == rank:
                self_puts += 1
            for r in range(m_per_rank):
                ag_buffers[peer][rank * m_per_rank + r] = list(ag_buffers[rank][rank * m_per_rank + r])
            signals[peer][rank] = signal_target

    return dict(ag_buffers=ag_buffers, signals=signals, self_puts=self_puts)
