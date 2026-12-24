"""Project-written TileScale kernel for K14: flat non-TMA ring reduce (#2587).

Project-written (项目自写): this source is authored by the project, not copied from
upstream. It targets the pinned TileScale API
(`tile-ai/tilescale@71e71457d40ed6e6a2dad297936bfdbff21d104b`, inventoried in
`documents/dist/TileScaleSubset.md`). Neither pinned TileScale tree (`71e71457`,
`9ba8a605`) has a non-TMA reduce-scatter fallback (#2683), so the main table recorded
this cell as out of scope until owner list 79 item 3c.

Algorithm mirrors Triton-distributed `kernel_ring_reduce_non_tma`
(`bench/dist/tutorials/T06/reduce_scatter_final.py`, `RS:639`):
- `in_buf` holds `NUM_SPLITS` flat segments of `ELEMS_PER_RANK` elements each and
  `out_buf` receives their element-wise sum.
- `NUM_PROGRAMS` CTAs walk the `cdiv(ELEMS_PER_RANK, BLOCK_SIZE)` blocks with the same
  persistent grid-stride loop (`for n in range(pid, num_blocks, npid)`).
- Each element sums segments in the ring order `(i + begin_idx + 1) % NUM_SPLITS`,
  `i = 0, ..., NUM_SPLITS - 1`, and the last block is masked at `ELEMS_PER_RANK`.
- No peer communication and no synchronization: the kernel consumes an already
  gathered buffer.

Port deviations from `kernel_ring_reduce_non_tma`:
- (a) The `tl.arange(0, BLOCK_SIZE)` vector of one program becomes a per-thread loop
  `elem = tx, tx + THREADS, ... < BLOCK_SIZE`. The port runs `THREADS = 128` threads per
  CTA; the Triton launch uses `num_warps=32`, that is 1024 threads, on the same 16
  programs.
- (b) The register accumulator with one masked store becomes an in-place
  read-modify-write on global `out_buf` (`NUM_SPLITS` stores per element).
- (c) The runtime argument `begin_idx` is computed in the kernel as
  `(T.get_rank() + BEGIN_OFFSET) % NUM_SPLITS`; it equals T06's `ctx.local_rank`
  only on a single node with `BEGIN_OFFSET = 0`.
- (d) The mask `c_offs < elems_per_rank * (segment + 1)` is written as the equivalent
  `off < ELEMS_PER_RANK` on the in-segment offset.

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
def kernel_ring_reduce_non_tma(
    ELEMS_PER_RANK,
    NUM_SPLITS,
    BLOCK_SIZE=32768,
    NUM_PROGRAMS=16,
    THREADS=128,
    BEGIN_OFFSET=0,
    dtype="bfloat16",
):
    NUM_BLOCKS = (ELEMS_PER_RANK + BLOCK_SIZE - 1) // BLOCK_SIZE

    @T.prim_func
    def main(
        in_buf: T.Tensor((NUM_SPLITS * ELEMS_PER_RANK,), dtype),
        out_buf: T.Tensor((ELEMS_PER_RANK,), dtype),
    ):
        with T.Kernel(NUM_PROGRAMS, threads=THREADS) as pid:
            rank = T.get_rank()
            tx = T.get_thread_binding(0)
            begin_idx = (rank + BEGIN_OFFSET) % NUM_SPLITS
            for n in T.serial(pid, NUM_BLOCKS, NUM_PROGRAMS):
                for elem in T.serial(tx, BLOCK_SIZE, THREADS):
                    off = BLOCK_SIZE * n + elem
                    if off < ELEMS_PER_RANK:
                        segment = (begin_idx + 1) % NUM_SPLITS
                        out_buf[off] = in_buf[ELEMS_PER_RANK * segment + off]
                        for i in T.serial(1, NUM_SPLITS):
                            segment = (i + begin_idx + 1) % NUM_SPLITS
                            out_buf[off] = out_buf[off] + in_buf[ELEMS_PER_RANK * segment + off]

    return main


def reference_ring_reduce_non_tma(in_flat, num_splits, begin_idx):
    """Pure-Python reference: ring-ordered sum of `num_splits` flat segments of `in_flat`.

    Exact for integer-valued inputs (no rounding is modelled).
    """
    if num_splits <= 0 or len(in_flat) % num_splits:
        raise ValueError(f"len(in_flat)={len(in_flat)} not divisible by num_splits={num_splits}")
    elems = len(in_flat) // num_splits
    order = [(i + begin_idx + 1) % num_splits for i in range(num_splits)]
    out = []
    for off in range(elems):
        acc = in_flat[elems * order[0] + off]
        for segment in order[1:]:
            acc = acc + in_flat[elems * segment + off]
        out.append(acc)
    return out


def reference_reduce_scatter(inputs_by_rank, *, begin_offset=0):
    """T06 intra-node scatter followed by K14 on every rank (single node, flat rows).

    `inputs_by_rank[r]` is rank r's flat `[world_size * elems_per_rank]` input; rank `dst`
    receives segment `dst` of every source rank, in source-rank order.
    """
    world = len(inputs_by_rank)
    elems = len(inputs_by_rank[0]) // world
    outputs = []
    for dst in range(world):
        gathered = []
        for src in range(world):
            gathered.extend(inputs_by_rank[src][dst * elems:(dst + 1) * elems])
        outputs.append(reference_ring_reduce_non_tma(gathered, world, (dst + begin_offset) % world))
    return outputs
