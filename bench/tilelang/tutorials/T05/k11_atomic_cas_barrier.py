"""TileScale port of Tutorial 05 (K11): Intra-Node Peer Atomic Barrier (#2587).

Authored project kernel targeting the pinned TileScale API
(`tile-ai/tilescale@71e71457d40ed6e6a2dad297936bfdbff21d104b`, inventoried in
`documents/dist/TileScaleSubset.md` and `documents/dist/PrimitiveSources.md` §§5.5-5.6).
The pinned upstream TileScale `71e71457` tree has no Tutorial 05 K11 barrier tutorial.

Surface-correspondence disclosure vs Triton-distributed K11 (`bench/dist/tutorials/T05/common_ops_k11.py`,
`barrier_all_intra_node_atomic_cas_block`):
- Triton-distributed K11 uses two SIMT `while atomic_cas(...)` loops (`0 -> 1` sys-release on
  remote `symm_flag[local_rank]` at `peer = thread_idx`, then `1 -> 0` sys-acquire on local
  `symm_flag[thread_idx]`, followed by `__syncthreads()`).
- Pinned TileScale `71e71457` (`tilelang.language.distributed.comm` / `sync`,
  `VeriTile/TileLang/Scale/Mem.lean`, `VeriTile/TileLang/DSL/Accepted.lean`) does NOT expose a
  device-side `atomic_cas` primitive in its distributed language surface.
- This port therefore implements the closest admitted TileScale `71e71457` single-block
  intra-node peer atomic barrier using `T.wait_eq` (`scope="sys", semantics="acquire"`) and
  `T.st` (`scope="sys", sem="release"`), preserving K11's exact one-CTA launch, per-peer thread
  assignment (`tx < LOCAL_WORLD_SIZE`), zero-initialized flag precondition, two-phase arrival +
  reset lifecycle (`0 -> SIGNAL_VALUE` remote release, `SIGNAL_VALUE -> RESET_VALUE` local
  acquire+reset, defaulting to `SIGNAL_VALUE = 1, RESET_VALUE = 0`), and trailing `T.sync_threads()`:
    1. Phase 1 (arrival / release): for `tx < LOCAL_WORLD_SIZE`, wait on remote
       `symm_flag[rank] == 0` at `peer=tx` (`scope="sys", semantics="acquire"`), then store
       `SIGNAL_VALUE` to remote `symm_flag[rank]` at `dst_pe=tx` (`scope="sys", sem="release"`).
    2. Phase 2 (acquire / reset): for `tx < LOCAL_WORLD_SIZE`, wait on local
       `symm_flag[tx] == SIGNAL_VALUE` (`scope="sys", semantics="acquire"`), then reset local
       `symm_flag[tx] = RESET_VALUE` (`scope="sys", sem="release", dst_pe=-1`).
    3. CTA join: `T.sync_threads()`.

TileScale 71e71457 conventions enforced here:
- `T.st` and `T.wait_eq` take indexed buffer elements directly (no outer `T.address_of`).
- Every cross-rank signal store and wait uses system scope (`scope="sys"`).
- No `T.barrier_blocks` or `T.sync_blocks` (E-TS19), and no `T.ld(..., nc=True)` (E-TS5).

Port deviations from `barrier_all_intra_node_atomic_cas_block` in `common_ops_k11.py`:
- (g) `local_rank_offset = rank - local_rank` is dropped and the flag is indexed by the global
  `rank`, so the port is valid only on a single node where `rank == local_rank`.
- (h) Each atomic compare-and-swap loop (`atomic_cas`) becomes a `T.wait_eq` followed by a
  separate `T.st`; this is sound here only because each flag word has a single writer per phase.
- (i) Phase 1 carries an `acquire` wait (`T.wait_eq(..., semantics="acquire")`) in addition to
  the `release` store (`T.st(..., sem="release")`), whereas the Triton-distributed CAS used
  release only.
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
def barrier_all_intra_node_kernel(
    LOCAL_WORLD_SIZE,
    SIGNAL_VALUE=1,
    RESET_VALUE=0,
    THREADS=128,
):
    @T.prim_func
    def main(
        symm_flag: T.Tensor((LOCAL_WORLD_SIZE,), "int32"),
    ):
        with T.Kernel(1, threads=THREADS) as pid:
            rank = T.get_rank()
            tx = T.get_thread_binding(0)
            if tx < LOCAL_WORLD_SIZE:
                T.wait_eq(
                    symm_flag[rank],
                    0,
                    peer=tx,
                    scope="sys",
                    semantics="acquire",
                )
                T.st(
                    symm_flag[rank],
                    SIGNAL_VALUE,
                    scope="sys",
                    sem="release",
                    dst_pe=tx,
                )
            if tx < LOCAL_WORLD_SIZE:
                T.wait_eq(
                    symm_flag[tx],
                    SIGNAL_VALUE,
                    scope="sys",
                    semantics="acquire",
                )
                T.st(
                    symm_flag[tx],
                    RESET_VALUE,
                    scope="sys",
                    sem="release",
                    dst_pe=-1,
                )
            T.sync_threads()

    return main


def reference_barrier_all_intra_node(
    local_world_size: int,
    *,
    rounds: int = 1,
    signal_value: int = 1,
    reset_value: int = 0,
):
    """Pure-Python reference for `rounds` sequential invocations of `barrier_all_intra_node_kernel`."""
    if local_world_size <= 0:
        raise ValueError("local_world_size must be positive")
    if rounds <= 0:
        raise ValueError("rounds must be positive")
    flags = [[0] * local_world_size for _ in range(local_world_size)]
    for rnd in range(rounds):
        # Phase 1: each rank checks peer slot == 0 and releases signal_value to peer[rank].
        for rank in range(local_world_size):
            for peer in range(local_world_size):
                if flags[peer][rank] != 0:
                    raise RuntimeError(
                        f"round {rnd}: rank {rank} expected peer {peer} slot {rank} == 0, got {flags[peer][rank]}"
                    )
        for rank in range(local_world_size):
            for peer in range(local_world_size):
                flags[peer][rank] = signal_value
        # Phase 2: each rank observes local slot == signal_value and stores reset_value.
        for rank in range(local_world_size):
            for peer in range(local_world_size):
                if flags[rank][peer] != signal_value:
                    raise RuntimeError(
                        f"round {rnd}: rank {rank} expected local slot {peer} == {signal_value}, got {flags[rank][peer]}"
                    )
        for rank in range(local_world_size):
            for peer in range(local_world_size):
                flags[rank][peer] = reset_value
    return dict(flags=flags, rounds=rounds)
