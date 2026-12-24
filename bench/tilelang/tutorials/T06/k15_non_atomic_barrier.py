"""Project-written TileScale kernel for K15: two-bank non-atomic intra-node barrier (#2587).

Project-written (项目自写): this source is authored by the project, not copied from
upstream. It targets the pinned TileScale API
(`tile-ai/tilescale@71e71457d40ed6e6a2dad297936bfdbff21d104b`, inventoried in
`documents/dist/TileScaleSubset.md`). Neither pinned TileScale tree (`71e71457`,
`9ba8a605`) has the fallback barrier helpers (#2683), so the main table recorded this
cell as out of scope until owner list 79 item 3c.

Algorithm mirrors Triton-distributed `barrier_all_intra_node_non_atomic_block`
(`bench/dist/tutorials/T06/common_ops_fallback.py`, `CO:184`): the one-round helper K16
(`k16_non_atomic_barrier_once.py`) runs on bank `[0, LOCAL_WORLD_SIZE)` and then on bank
`[LOCAL_WORLD_SIZE, 2 * LOCAL_WORLD_SIZE)` with the same target value. Each round is:
thread `tx < LOCAL_WORLD_SIZE` stores `TARGET_VALUE` to peer `tx`'s word
`bank + rank` (system-scope release), spins on the local word `bank + tx`
(system-scope acquire) and then the CTA joins with `T.sync_threads()`.

Port deviations from `barrier_all_intra_node_non_atomic_block`:
- (a) The two helper calls are inlined in one `T.prim_func`, as in the Lean model
  `k15Body` of the Triton-distributed row.
- (b) The flag buffer is declared with `2 * LOCAL_WORLD_SIZE` words, the documented
  precondition. The pinned T06 host allocates `LOCAL_WORLD_SIZE` words (finding F05,
  #2560); that host shape cannot be expressed against this signature.
- (c) `local_rank_offset = rank - local_rank` is dropped and the flag is indexed by
  the global `rank`; the port is valid only on a single node where `rank == local_rank`.
- (d) `dl.symm_at` plus `st`/`ld` become `T.st(..., dst_pe=tx)` and `T.wait_eq`, as in K16.
- (e) The runtime `target_value` becomes the compile-time `TARGET_VALUE`; a host that
  advances the target (`BarrierAllContext.target_value += 1`) compiles one kernel per value.
- (f) Triton accepts int32 or int64 flags (`tl.static_assert` on
  `symm_flags.dtype.element_ty`); the port declares int32 flags only.

No proof covers this file yet; the proof waits for the #2597 approach.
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
def barrier_all_intra_node_non_atomic_block(
    LOCAL_WORLD_SIZE,
    TARGET_VALUE=1,
    THREADS=128,
):
    @T.prim_func
    def main(
        symm_flags: T.Tensor((2 * LOCAL_WORLD_SIZE,), "int32"),
    ):
        with T.Kernel(1, threads=THREADS) as pid:
            rank = T.get_rank()
            tx = T.get_thread_binding(0)
            if tx < LOCAL_WORLD_SIZE:
                T.st(
                    symm_flags[rank],
                    TARGET_VALUE,
                    scope="sys",
                    sem="release",
                    dst_pe=tx,
                )
                T.wait_eq(
                    symm_flags[tx],
                    TARGET_VALUE,
                    scope="sys",
                    semantics="acquire",
                )
            T.sync_threads()
            if tx < LOCAL_WORLD_SIZE:
                T.st(
                    symm_flags[LOCAL_WORLD_SIZE + rank],
                    TARGET_VALUE,
                    scope="sys",
                    sem="release",
                    dst_pe=tx,
                )
                T.wait_eq(
                    symm_flags[LOCAL_WORLD_SIZE + tx],
                    TARGET_VALUE,
                    scope="sys",
                    semantics="acquire",
                )
            T.sync_threads()

    return main


def reference_barrier_two_bank(local_world_size, targets, init=0):
    """Pure-Python reference for consecutive launches with the given target values on all ranks.

    Returns every rank's final `2 * local_world_size` flag words.
    """
    flags = [[init] * (2 * local_world_size) for _ in range(local_world_size)]
    for target in targets:
        for bank in (0, local_world_size):
            for src in range(local_world_size):
                for dst in range(local_world_size):
                    flags[dst][bank + src] = target
    return flags
