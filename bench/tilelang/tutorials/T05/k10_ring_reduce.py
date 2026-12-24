"""TileScale port of Tutorial 05 (K10): Intra-Node Ring Reduce (#2587).

Authored project kernel targeting the pinned TileScale API
(`tile-ai/tilescale@71e71457d40ed6e6a2dad297936bfdbff21d104b`, inventoried in
`documents/dist/TileScaleSubset.md` and `documents/dist/PrimitiveSources.md` §§5.5-5.6).
The pinned upstream TileScale `71e71457` tree has no Tutorial 05 ring-reduce tutorial
(separate from the upstream TMA helper `kernel_ring_reduce_tma` covered by K13).

Algorithm mirrors repaired Triton-distributed T05 (`bench/dist/tutorials/T05/05-intra-node-reduce-scatter-fixed.py`,
`kernel_ring_reduce`):
- Consumes the pre-gathered local scatter buffer `c_buf` of shape `(M_PER_RANK * NUM_SPLITS, N)`
  and writes the reduced output tile into `out_buf` of shape `(M_PER_RANK, N)`.
- Grid has `TOTAL_TILES = (M_PER_RANK // BLOCK_M) * (N // BLOCK_N)` CTAs; CTA `pid` owns
  disjoint 2D tile `(tile_m, tile_n) = (pid // NUM_TILES_N, pid % NUM_TILES_N)`.
- Within each CTA, thread `tx` processes disjoint tile elements `elem = tx, tx + THREADS, ... < BLOCK_M * BLOCK_N`:
    1. Starts cyclic ring accumulation from `cur_rank = (begin_idx + 1) % NUM_SPLITS`
       (where `begin_idx = (rank + BEGIN_OFFSET) % NUM_SPLITS`, matching T05's `begin_idx = local_rank`
       when `BEGIN_OFFSET = 0`).
    2. Iterates `i = 1, ..., NUM_SPLITS - 1`, accumulating `c_buf[cur_rank * M_PER_RANK + row, col]`
       for `cur_rank = (i + begin_idx + 1) % NUM_SPLITS` into `out_buf[row, col]` in exact cyclic ring order.
- Contains zero remote peer communication or synchronization calls (purely local consumer on
  the already-gathered buffer `c_buf`); no `T.barrier_blocks` or `T.sync_blocks` (E-TS19),
  and no `T.ld(..., nc=True)` (E-TS5).

Port deviations from `kernel_ring_reduce` in `05-intra-node-reduce-scatter-fixed.py`:
- (a) Persistent grid-stride loop (`for tile_id in range(pid, total_tiles, num_pid)`) and the
  second `num_sms`-capped launch branch are replaced by one tile per CTA.
- (b) `tl.cdiv` tile counts with descriptor boundary handling become floor division
  (`M_PER_RANK // BLOCK_M`, `N // BLOCK_N`); the port requires `M_PER_RANK % BLOCK_M == 0`
  and `N % BLOCK_N == 0`, and silently drops tail tiles otherwise.
- (c) Register-tile accumulator with a single store becomes an in-place read-modify-write on
  global `out_buf` (`NUM_SPLITS` global stores per element).
- (d) Runtime argument `begin_idx` is recomputed as `(T.get_rank() + BEGIN_OFFSET) % NUM_SPLITS`,
  matching T05's `local_rank` only on a single node with `BEGIN_OFFSET = 0`.
- (e) TMA descriptor tile loads become per-thread scalar accesses.
- (f) Default block shape is `16x64` instead of `256x64` or `256x128`.
"""
import math
import struct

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
def kernel_ring_reduce(
    M_PER_RANK,
    N,
    NUM_SPLITS,
    BLOCK_M=16,
    BLOCK_N=64,
    THREADS=128,
    BEGIN_OFFSET=0,
    dtype="bfloat16",
):
    NUM_TILES_M = M_PER_RANK // BLOCK_M
    NUM_TILES_N = N // BLOCK_N
    TOTAL_TILES = NUM_TILES_M * NUM_TILES_N
    TILE_ELEMS = BLOCK_M * BLOCK_N

    @T.prim_func
    def main(
        c_buf: T.Tensor((M_PER_RANK * NUM_SPLITS, N), dtype),
        out_buf: T.Tensor((M_PER_RANK, N), dtype),
    ):
        with T.Kernel(TOTAL_TILES, threads=THREADS) as pid:
            rank = T.get_rank()
            tx = T.get_thread_binding(0)
            tile_m = pid // NUM_TILES_N
            tile_n = pid % NUM_TILES_N
            begin_idx = (rank + BEGIN_OFFSET) % NUM_SPLITS
            for elem in T.serial(tx, TILE_ELEMS, THREADS):
                local_m = elem // BLOCK_N
                local_n = elem % BLOCK_N
                row = tile_m * BLOCK_M + local_m
                col = tile_n * BLOCK_N + local_n
                cur_rank = (begin_idx + 1) % NUM_SPLITS
                out_buf[row, col] = c_buf[cur_rank * M_PER_RANK + row, col]
                for i in T.serial(1, NUM_SPLITS):
                    cur_rank = (i + begin_idx + 1) % NUM_SPLITS
                    out_buf[row, col] = out_buf[row, col] + c_buf[cur_rank * M_PER_RANK + row, col]

    return main


def _round_bf16(value: float) -> float:
    """Round a Python float to the nearest representable IEEE-754 bfloat16 value (ties to even)."""
    if math.isnan(value):
        return float("nan")
    if math.isinf(value):
        return value
    try:
        raw_f32 = struct.pack("<f", value)
    except OverflowError:
        return math.copysign(float("inf"), value)
    bits = struct.unpack("<I", raw_f32)[0]
    upper, lower = bits >> 16, bits & 0xFFFF
    if lower > 0x8000 or (lower == 0x8000 and (upper & 1)):
        upper += 1
    upper &= 0xFFFF
    return struct.unpack("<f", struct.pack("<I", upper << 16))[0]


def reference_ring_reduce(scatter_buf, num_splits, begin_idx, *, bf16=False):
    """Pure-Python reference for K10 cyclic ring accumulation over pre-gathered `scatter_buf`.

    `scatter_buf` has shape `(num_splits * m_per_rank, n)` as nested lists.
    """
    if num_splits <= 0:
        raise ValueError("num_splits must be positive")
    total_m = len(scatter_buf)
    if total_m % num_splits != 0:
        raise ValueError(f"total_m={total_m} not divisible by num_splits={num_splits}")
    m_per_rank = total_m // num_splits
    n_cols = len(scatter_buf[0]) if total_m > 0 else 0
    order = [(begin_idx + 1 + step) % num_splits for step in range(num_splits)]
    out = []
    for row in range(m_per_rank):
        out_row = []
        for col in range(n_cols):
            val0 = scatter_buf[order[0] * m_per_rank + row][col]
            acc = _round_bf16(float(val0)) if bf16 else val0
            for shard in order[1:]:
                nxt = scatter_buf[shard * m_per_rank + row][col]
                if bf16:
                    acc = _round_bf16(acc + _round_bf16(float(nxt)))
                else:
                    acc = acc + nxt
            out_row.append(acc)
        out.append(out_row)
    return out


def reference_reduce_scatter(inputs_by_rank, *, begin_offset=0, bf16=False):
    """Pure-Python end-to-end T05 intra-node scatter + K10 ring reduce across all ranks."""
    world_size = len(inputs_by_rank)
    if world_size == 0:
        raise ValueError("world_size must be positive")
    total_m = len(inputs_by_rank[0])
    if total_m % world_size != 0:
        raise ValueError(f"total_m={total_m} not divisible by world_size={world_size}")
    m_per_rank = total_m // world_size
    outputs = []
    for dst in range(world_size):
        scatter_buf = []
        for src in range(world_size):
            scatter_buf.extend(
                [list(row) for row in inputs_by_rank[src][dst * m_per_rank : (dst + 1) * m_per_rank]]
            )
        begin_idx = (dst + begin_offset) % world_size
        outputs.append(reference_ring_reduce(scatter_buf, world_size, begin_idx, bf16=bf16))
    return outputs
