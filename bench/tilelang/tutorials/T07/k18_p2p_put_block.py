"""Project-written (项目自写) TileScale kernel for K18, the Tutorial 07 inter-node relay put (#2587).

Owner list 79 item 3c. The pinned TileScale trees (`tile-ai/tilescale@71e71457d40ed6e6a2dad297936bfdbff21d104b`
and the DeepEP v1 pin `9ba8a605`) have no counterpart for K18 (#2683), so this kernel was written
for this project. It is not an upstream TileScale kernel and must not be presented as one.
No Lean proof exists for it; the proof waits for the #2597 approach.

Algorithm mirrors Triton-distributed `nvshmem_device_producer_p2p_put_block_kernel`
(`bench/dist/tutorials/T07/07-overlapping-allgather-gemm-fixed.py`, the T07 relay K18 launched by
`inter_node_allgather` with grid `(n_nodes - 1,)`):
- `n_nodes = WORLD_SIZE // LOCAL_WORLD_SIZE`, `local_rank = rank % LOCAL_WORLD_SIZE`,
  `node_rank = rank // LOCAL_WORLD_SIZE`.
- CTA `pid` handles `i = pid, pid + NUM_CTAS, ... < n_nodes - 1` (the upstream grid-stride loop) and
  sends this rank's segment `ag_buffer[rank * M_PER_RANK : (rank + 1) * M_PER_RANK, :]` to the same
  offset on `peer = local_rank + (node_rank + i + 1) % n_nodes * LOCAL_WORLD_SIZE`, the rank with the
  same local rank on another node, then publishes `signal_buffer[rank] = SIGNAL_TARGET` on that peer.

Port deviations from the Triton-distributed K18:
- (a) The fused NVSHMEM `putmem_signal_block` (E-NV8, data then signal SET) becomes
  `T.put_block`, `T.sync_threads()` and one thread-0 `T.st(..., scope="sys", sem="release", dst_pe=peer)`,
  the same split as the TileScale K2 port (T02). That this order delivers the data before the flag
  is a reading of the TileScale primitives, not a proved fact.
- (b) The signal word is `int32` instead of an eight-byte NVSHMEM signal object.
- (c) The count passed to `T.put_block` is in elements (`M_PER_RANK * N`), not bytes.
- (d) The GPU batch runs logical nodes (`LOCAL_WORLD_SIZE = 1`) on one NVLink pair; no inter-node
  transport is exercised.
- (e) The CTA count is the parameter `NUM_CTAS`; upstream launches the grid `(n_nodes - 1,)`. The
  grid-stride loop computes the same puts for any `NUM_CTAS >= 1`.
- (f) The block size is `THREADS` (default 128) in place of upstream `num_warps=32` (1024 threads).

TileScale 71e71457 conventions: `T.put_block(T.address_of(src), T.address_of(dst), count, dst_pe=...)`
takes src first; `T.st` takes the indexed element directly with explicit `dst_pe`; no
`T.barrier_blocks` or `T.sync_blocks` (E-TS19), no `T.ld(..., nc=True)` (E-TS5).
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
def p2p_put_block_kernel(
    WORLD_SIZE,
    LOCAL_WORLD_SIZE,
    M_PER_RANK,
    N,
    NUM_CTAS,
    SIGNAL_TARGET=1,
    THREADS=128,
    dtype="float16",
):
    N_NODES = WORLD_SIZE // LOCAL_WORLD_SIZE

    @T.prim_func
    def main(
        ag_buffer: T.Tensor((WORLD_SIZE * M_PER_RANK, N), dtype),
        signal_buffer: T.Tensor((WORLD_SIZE,), "int32"),
    ):
        with T.Kernel(NUM_CTAS, threads=THREADS) as pid:
            rank = T.get_rank()
            tx = T.get_thread_binding(0)
            local_rank = rank % LOCAL_WORLD_SIZE
            node_rank = rank // LOCAL_WORLD_SIZE
            for i in T.serial(pid, N_NODES - 1, NUM_CTAS):
                peer = local_rank + (node_rank + i + 1) % N_NODES * LOCAL_WORLD_SIZE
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


def reference_p2p_put_block(local_slices, local_world_size, num_ctas, signal_target=1):
    """Pure-Python reference: per-rank `ag_buffer` rows and `signal_buffer` after one K18 launch.

    The host stages `local_slices[r]` at rows `r * m_per_rank` of rank `r`'s buffer and leaves every
    other row zero and every signal zero. Returns `ag_buffers[r]` (list of rows), `signals[r]` and
    the list of `(src, peer)` puts.
    """
    world_size = len(local_slices)
    if world_size == 0 or local_world_size <= 0 or world_size % local_world_size:
        raise ValueError("world_size must be a positive multiple of local_world_size")
    if num_ctas <= 0:
        raise ValueError("num_ctas must be positive")
    m_per_rank = len(local_slices[0])
    n_cols = len(local_slices[0][0]) if m_per_rank else 0
    n_nodes = world_size // local_world_size

    ag_buffers = [[[0] * n_cols for _ in range(world_size * m_per_rank)] for _ in range(world_size)]
    signals = [[0] * world_size for _ in range(world_size)]
    for rank in range(world_size):
        for r in range(m_per_rank):
            ag_buffers[rank][rank * m_per_rank + r] = list(local_slices[rank][r])

    puts = []
    for rank in range(world_size):
        local_rank, node_rank = rank % local_world_size, rank // local_world_size
        for pid in range(num_ctas):
            for i in range(pid, n_nodes - 1, num_ctas):
                peer = local_rank + (node_rank + i + 1) % n_nodes * local_world_size
                puts.append((rank, peer))
                for r in range(m_per_rank):
                    ag_buffers[peer][rank * m_per_rank + r] = list(local_slices[rank][r])
                signals[peer][rank] = signal_target
    return dict(ag_buffers=ag_buffers, signals=signals, puts=puts)
