"""Project-written TileScale kernel for K16: one round of the non-atomic intra-node barrier (#2587).

Project-written (项目自写): this source is authored by the project, not copied from
upstream. It targets the pinned TileScale API
(`tile-ai/tilescale@71e71457d40ed6e6a2dad297936bfdbff21d104b`, inventoried in
`documents/dist/TileScaleSubset.md`). Neither pinned TileScale tree (`71e71457`,
`9ba8a605`) has the fallback barrier helpers (#2683), so the main table recorded this
cell as out of scope until owner list 79 item 3c.

Algorithm mirrors Triton-distributed `_barrier_all_intra_node_non_atomic_once_block`
(`bench/dist/tutorials/T06/common_ops_fallback.py`, `CO:172`):
- One CTA; thread `tx < LOCAL_WORLD_SIZE` stands for peer `tx`.
- It stores `TARGET_VALUE` to the peer's flag word `BANK_OFFSET + rank` with a
  system-scope release, then spins on the local word `BANK_OFFSET + tx` with a
  system-scope acquire until it reads `TARGET_VALUE`.
- `T.sync_threads()` joins the CTA.

Port deviations from `_barrier_all_intra_node_non_atomic_once_block`:
- (a) The pointer argument `symm_flags + offset` becomes the buffer `symm_flags` of
  `FLAG_WORDS` words plus the compile-time `BANK_OFFSET`; the factory refuses
  `BANK_OFFSET + LOCAL_WORLD_SIZE > FLAG_WORDS`, so the bank always lies inside the
  buffer.
- (b) `local_rank_offset = rank - local_rank` is dropped and the flag is indexed by
  the global `rank`; the port is valid only on a single node where `rank == local_rank`.
- (c) `dl.symm_at` plus `st(..., scope="sys", semantic="release")` becomes
  `T.st(..., scope="sys", sem="release", dst_pe=tx)`; the `ld(..., acquire)` spin
  becomes `T.wait_eq(..., scope="sys", semantics="acquire")`.
- (d) The runtime `target_value` becomes the compile-time `TARGET_VALUE`; a host that
  advances the target compiles one kernel per value.
- (e) Triton accepts int32 or int64 flags (the `tl.static_assert` in its caller K15);
  the port declares int32 flags only.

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
def barrier_all_intra_node_non_atomic_once_block(
    LOCAL_WORLD_SIZE,
    FLAG_WORDS,
    BANK_OFFSET=0,
    TARGET_VALUE=1,
    THREADS=128,
):
    if BANK_OFFSET < 0 or BANK_OFFSET + LOCAL_WORLD_SIZE > FLAG_WORDS:
        raise ValueError(f"bank [{BANK_OFFSET}, {BANK_OFFSET + LOCAL_WORLD_SIZE}) outside {FLAG_WORDS} flag words")

    @T.prim_func
    def main(
        symm_flags: T.Tensor((FLAG_WORDS,), "int32"),
    ):
        with T.Kernel(1, threads=THREADS) as pid:
            rank = T.get_rank()
            tx = T.get_thread_binding(0)
            if tx < LOCAL_WORLD_SIZE:
                T.st(
                    symm_flags[BANK_OFFSET + rank],
                    TARGET_VALUE,
                    scope="sys",
                    sem="release",
                    dst_pe=tx,
                )
                T.wait_eq(
                    symm_flags[BANK_OFFSET + tx],
                    TARGET_VALUE,
                    scope="sys",
                    semantics="acquire",
                )
            T.sync_threads()

    return main


def reference_barrier_once(local_world_size, flag_words, calls, init=0):
    """Pure-Python reference for a sequence of `(bank_offset, target_value)` launches on all ranks.

    Returns every rank's final flag words. Each launch writes `target_value` into word
    `bank_offset + src` of every rank for every source rank `src`.
    """
    flags = [[init] * flag_words for _ in range(local_world_size)]
    for bank_offset, target in calls:
        if bank_offset < 0 or bank_offset + local_world_size > flag_words:
            raise ValueError(f"bank {bank_offset} outside {flag_words} flag words")
        for src in range(local_world_size):
            for dst in range(local_world_size):
                flags[dst][bank_offset + src] = target
    return flags
