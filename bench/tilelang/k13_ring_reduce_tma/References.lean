-- Source: tile-ai/tilescale@71e71457d40ed6e6a2dad297936bfdbff21d104b examples/distributed/gemm_reducescatter/reduce_scatter_utils.py:172-198
-- Licence: MIT
-- Changes: transcribed to Lean; verbatim tilescale quotation of kernel_ring_reduce_tma without host JIT option
import VeriTile.TileLang

/-! Dedicated TileScale counterpart for K13 (`kernel_ring_reduce_tma`).
Pinned verbatim to `tile-ai/tilescale@71e71457d40ed6e6a2dad297936bfdbff21d104b`,
`examples/distributed/gemm_reducescatter/reduce_scatter_utils.py:172-198`.
Checked for full Python AST parity by `bench/tilelang/k13_ring_reduce_tma/check_sources.py`. -/
namespace VeriTile.Bench.TileScale.K13RingReduceTMA
open VeriTile.TileLang

/-- Verbatim `tilescale { ... }` quotation of `kernel_ring_reduce_tma` / `_kernel_ring_reduce_tma`
from `reduce_scatter_utils.py:172-198` (omitting only the host `@tilelang.jit(compile_once=True)` option). -/
def program : Program := tilescale {
  def kernel_ring_reduce_tma(M_per_rank, N, block_M, block_N, begin_idx, num_splits, threads, persistent=False, dtype=T.float16, accum_dtype=T.float32): {
    @T.prim_func def _kernel_ring_reduce_tma(C: T.Tensor((M_per_rank * num_splits, N), dtype), output: T.Tensor((M_per_rank, N), dtype)): {
      with T.Kernel(T.ceildiv(M_per_rank, block_M), T.ceildiv(N, block_N), threads=threads) as (bx, by): {
        data_shared = T.alloc_shared((block_M, block_N), dtype);
        init_shared = T.alloc_shared((block_M, block_N), dtype);
        data_local = T.alloc_fragment((block_M, block_N), dtype);
        accum = T.alloc_fragment((block_M, block_N), accum_dtype);
        cur_rank = (begin_idx + 1) % num_splits;
        T.copy(C[cur_rank * M_per_rank + bx * block_M, by * block_N], init_shared);
        T.copy(init_shared, accum);
        for i in T.Pipelined(num_splits - 1, num_stages=0): {
          cur_rank = (i + 1 + begin_idx + 1) % num_splits;
          T.copy(C[cur_rank * M_per_rank + bx * block_M, by * block_N], data_shared);
          T.copy(data_shared, data_local);
          for i, j in T.Parallel(block_M, block_N): {
            accum[i, j] += data_local[i, j]
          }
        };
        T.copy(accum, output[bx * block_M, by * block_N])
      }
    };
    return _kernel_ring_reduce_tma
  }
}

end VeriTile.Bench.TileScale.K13RingReduceTMA
