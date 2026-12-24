"""Project-written (项目自写) TileScale kernel for K21, the Tutorial 08 ring reduction add (#2587).

Owner list 79 item 3c. The pinned TileScale trees (`tile-ai/tilescale@71e71457d40ed6e6a2dad297936bfdbff21d104b`
and the DeepEP v1 pin `9ba8a605`) have no ring-mesh reduce-scatter and no counterpart for K21
(#2683), so this kernel was written for this project. It is not an upstream TileScale kernel and
must not be presented as one. No Lean proof exists for it; the proof waits for the #2597 approach.

Algorithm mirrors Triton-distributed `add_continuous_kernel`
(`bench/dist/tutorials/T08/reduce_scatter_mesh_fixed.py`, RS:185-195, launched by `add_continuous`
with `num_ctas = 16`):
- `n_blocks = ceil(N / BLOCK_SIZE)`; CTA `pid` handles blocks `n = pid, pid + NUM_CTAS, ...`
  (the upstream grid-stride loop).
- Within block `n`, element `offs = n * BLOCK_SIZE + j` for `j < BLOCK_SIZE` is written as
  `out[offs] = lhs[offs] + rhs[offs]` when `offs < N` (the upstream mask).

Port deviations from the Triton-distributed K21:
- (a) The `tl.arange` block vector becomes a per-thread scalar loop
  `j = tx, tx + THREADS, ... < BLOCK_SIZE`.
- (b) `BLOCK_SIZE` is a parameter (upstream derives `num_warps * 32 * 16 // itemsize`, 8192 for BF16
  at 32 warps); the GPU batch uses smaller blocks so that several blocks share a CTA.
- (c) The kernel issues no communication; in the T08 ring it consumes a segment that the K19/K20
  path delivered, and that handoff is not part of this kernel or its GPU batch.

TileScale 71e71457 conventions: no `T.barrier_blocks` or `T.sync_blocks` (E-TS19), no
`T.ld(..., nc=True)` (E-TS5), no NVSHMEM names.
"""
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
def add_continuous_kernel(
    N,
    BLOCK_SIZE,
    NUM_CTAS,
    THREADS=128,
    dtype="bfloat16",
):
    N_BLOCKS = (N + BLOCK_SIZE - 1) // BLOCK_SIZE

    @T.prim_func
    def main(
        lhs: T.Tensor((N,), dtype),
        rhs: T.Tensor((N,), dtype),
        out: T.Tensor((N,), dtype),
    ):
        with T.Kernel(NUM_CTAS, threads=THREADS) as pid:
            tx = T.get_thread_binding(0)
            for n in T.serial(pid, N_BLOCKS, NUM_CTAS):
                for j in T.serial(tx, BLOCK_SIZE, THREADS):
                    offs = n * BLOCK_SIZE + j
                    if offs < N:
                        out[offs] = lhs[offs] + rhs[offs]

    return main


def round_bf16_bits(value):
    """BF16 bit pattern nearest to a finite Python float, ties to even.

    The exact sum of two BF16 values fits in binary64, so this rounds once; packing to binary32
    first and then to BF16 could round twice.
    """
    upper = struct.unpack("<I", struct.pack("<f", value))[0] >> 16
    finite = [b & 0xFFFF for b in (upper - 1, upper, upper + 1) if abs(bf16_value(b)) != float("inf")
              and bf16_value(b) == bf16_value(b)]
    return min(finite, key=lambda b: (abs(bf16_value(b) - value), b & 1))


def bf16_value(bits):
    return struct.unpack("<f", struct.pack("<I", (bits & 0xFFFF) << 16))[0]


def reference_add_continuous(lhs_bits, rhs_bits, block_size, num_ctas):
    """Pure-Python reference on BF16 bit patterns: `out` bits, or `None` where no CTA writes.

    Follows the grid-stride loop and the mask, so an element is written exactly when some CTA
    reaches its block and `offs < N`.
    """
    n = len(lhs_bits)
    if len(rhs_bits) != n or block_size <= 0 or num_ctas <= 0:
        raise ValueError("expected equal-length operands and positive block size and CTA count")
    n_blocks = (n + block_size - 1) // block_size
    out = [None] * n
    for pid in range(num_ctas):
        for blk in range(pid, n_blocks, num_ctas):
            for j in range(block_size):
                offs = blk * block_size + j
                if offs < n:
                    out[offs] = round_bf16_bits(bf16_value(lhs_bits[offs]) + bf16_value(rhs_bits[offs]))
    return out
