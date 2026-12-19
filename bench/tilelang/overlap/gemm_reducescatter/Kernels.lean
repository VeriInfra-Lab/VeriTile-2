-- Source: tile-ai/tilescale@71e71457d40ed6e6a2dad297936bfdbff21d104b examples/distributed/gemm_reducescatter/example_gemm_rs_overlapped.py:14-74; tile-ai/tilescale@71e71457d40ed6e6a2dad297936bfdbff21d104b examples/distributed/gemm_reducescatter/example_gemm_rs_specialized.py:17-162; tile-ai/tilescale@71e71457d40ed6e6a2dad297936bfdbff21d104b examples/distributed/gemm_reducescatter/reduce_scatter_utils.py:172-198
-- Licence: MIT
-- Changes: transcribed to Lean, with host wrappers separated as detailed in REPORT.md
import VeriTile.TileLang
import VeriTile.TileLang.Scale.Mem

/-! #293. See REPORT.md for all three source spans and the host operations outside the quotations. -/
namespace VeriTile.Bench.TileScale.GemmReduceScatter
open VeriTile.TileLang
set_option maxRecDepth 8192
set_option maxHeartbeats 2000000

def overlapped : Program := tilescale {
  def gemm_kernel(M, N, K, num_local_rank, block_M, block_N, block_K, threads, persistent=False, dtype=T.float16, accum_dtype=T.float32): {
    M_per_rank = T.ceildiv(M, num_local_rank);
    GROUP_SIZE_M = 8;
    @T.macro def swizzle_2d(tile_id, num_pid_m, num_pid_n): {
      num_pid_in_group = GROUP_SIZE_M * num_pid_n;
      group_id = tile_id // num_pid_in_group;
      first_pid_m = group_id * GROUP_SIZE_M;
      group_size_m = T.min(num_pid_m - first_pid_m, GROUP_SIZE_M);
      pid_m = first_pid_m + tile_id % group_size_m;
      pid_n = tile_id % num_pid_in_group // group_size_m;
      coords = (pid_m, pid_n);
      return coords
    };
    @T.prim_func def main(A: T.Tensor((M, K // num_local_rank), dtype), B: T.Tensor((K // num_local_rank, N), dtype), scatter_signal_buf: T.Tensor(num_local_rank, T.uint32), counter_signal_buf: T.Tensor(num_local_rank, T.uint32), C: T.Tensor((M, N), dtype)): {
      with T.Kernel(T.ceildiv(M, block_M) * T.ceildiv(N, block_N), threads=threads) as bid: {
        local_rank = T.get_rank();
        A_shared = T.alloc_shared((block_M, block_K), dtype);
        B_shared = T.alloc_shared((block_K, block_N), dtype);
        C_shared = T.alloc_shared((block_M, block_N), dtype);
        C_local = T.alloc_fragment((block_M, block_N), accum_dtype);
        val = T.alloc_local((1,), T.uint32);
        num_pid_m = T.ceildiv(M, block_M);
        num_pid_n = T.ceildiv(N, block_N);
        pid_m_, pid_n = swizzle_2d(bid, num_pid_m, num_pid_n);
        pid_m_offset = (local_rank + 1) * M_per_rank // block_M;
        pid_m = (pid_m_ + pid_m_offset) % num_pid_m;
        tid = T.get_thread_binding(0);
        T.clear(C_local);
        for k in T.Pipelined(T.ceildiv(K // num_local_rank, block_K), num_stages=3): {
          T.copy(A[pid_m * block_M, k * block_K], A_shared);
          T.copy(B[k * block_K, pid_n * block_N], B_shared);
          T.gemm(A_shared, B_shared, C_local)
        };
        T.copy(C_local, C_shared);
        T.copy(C_shared, C[pid_m * block_M, pid_n * block_N]);
        segment_start = pid_m * block_M // M_per_rank;
        segment_end = (T.min((pid_m + 1) * block_M, M) - 1) // M_per_rank;
        segment = segment_start + tid;
        if segment <= segment_end: {
          m_start = M_per_rank * segment;
          m_end = M_per_rank * (segment + 1) - 1;
          tiled_m_start = m_start // block_M;
          tiled_m_end = m_end // block_M;
          tiled_m_size = tiled_m_end - tiled_m_start + 1;
          val[0] = atom_add(counter_signal_buf[segment], 1, scope="gpu", sem="release");
          if T.Cast(T.int32, val[0]) == num_pid_n * tiled_m_size - 1: {
            T.st(scatter_signal_buf[segment], 1, scope="gpu", sem="release")
          }
        }
      }
    };
    return main
  }
}

def specialized : Program := tilescale {
  def gemm_rs_specialized_kernel(M, N, K, num_ranks, block_M, block_N, block_K, threads, group_size_m, pipeline_stages, use_tma_epilogue, dtype=T.bfloat16): {
    sm_num = get_num_sms();
    K_per_rank = K // num_ranks;
    M_per_rank = M // num_ranks;
    m_blocks = T.ceildiv(M, block_M);
    n_blocks = T.ceildiv(N, block_N);
    k_blocks = T.ceildiv(K_per_rank, block_K);
    blocks_per_rank = m_blocks // num_ranks;
    total_tiles = m_blocks * n_blocks;
    waves = T.ceildiv(total_tiles, sm_num);
    accum_dtype = T.float32;
    store_block_M = block_M // 2;
    @T.macro def tile_coords(tile_id, local_rank): {
      rotation = (local_rank + 1) * blocks_per_rank * n_blocks % total_tiles;
      rotated = (tile_id + rotation) % total_tiles;
      super_rows = m_blocks // group_size_m * group_size_m;
      final_rows = m_blocks - super_rows;
      final_rows_safe = T.max(final_rows, 1);
      super_tiles = group_size_m * n_blocks;
      is_super_tile = rotated < super_rows * n_blocks;
      remainder_id = rotated - super_rows * n_blocks;
      by = T.if_then_else(is_super_tile, group_size_m * (rotated // super_tiles) + rotated % group_size_m, super_rows + remainder_id % final_rows_safe);
      bx = T.if_then_else(is_super_tile, rotated % super_tiles // group_size_m, remainder_id // final_rows_safe);
      coords = (by, bx);
      return coords
    };
    @T.macro def materialized_tile_coords(tile_id, local_rank): {
      by_expr, bx_expr = tile_coords(tile_id, local_rank);
      by = T.alloc_var(T.int32);
      bx = T.alloc_var(T.int32);
      by = by_expr;
      bx = bx_expr;
      coords = (by, bx);
      return coords
    };
    @T.prim_func def main(A: T.Tensor((M, K_per_rank), dtype), B: T.Tensor((K_per_rank, N), dtype), C: T.Tensor((M_per_rank, N), dtype)): {
      with T.Kernel(sm_num, threads=threads) as bid: {
        local_rank = T.get_rank();
        A_shared_low = T.alloc_shared((store_block_M, block_K), dtype);
        A_shared_high = T.alloc_shared((store_block_M, block_K), dtype);
        B_shared = T.alloc_shared((block_K, block_N), dtype);
        C_local_low = T.alloc_fragment((store_block_M, block_N), accum_dtype);
        C_local_high = T.alloc_fragment((store_block_M, block_N), accum_dtype);
        C_shared = T.alloc_shared((store_block_M, block_N), dtype);
        for w in T.serial(waves): {
          tile_id = bid + w * sm_num;
          if tile_id < total_tiles: {
            by, bx = materialized_tile_coords(tile_id, local_rank);
            dst_rank = by // blocks_per_rank;
            local_by = by - dst_rank * blocks_per_rank;
            T.clear(C_local_low);
            T.clear(C_local_high);
            for k in T.Pipelined(k_blocks, num_stages=pipeline_stages): {
              T.copy(A[by * block_M, k * block_K], A_shared_low);
              T.copy(A[by * block_M + store_block_M, k * block_K], A_shared_high);
              T.copy(B[k * block_K, bx * block_N], B_shared);
              T.gemm(A_shared_low, B_shared, C_local_low);
              T.gemm(A_shared_high, B_shared, C_local_high)
            };
            T.copy(C_local_low, C_shared);
            T.sync_threads(0, threads);
            if use_tma_epilogue: {
              T.atomic_add(C[local_by * block_M:local_by * block_M + store_block_M, bx * block_N:(bx + 1) * block_N], C_shared, use_tma=True, tma_wait_complete=True, dst_pe=dst_rank)
            } else: {
              tid = T.get_thread_binding();
              for idx in T.serial(tid, store_block_M * block_N // 2, threads): {
                elem = idx * 2;
                T.atomic_addx2(C[local_by * block_M + elem // block_N, bx * block_N + elem % block_N], C_shared[elem // block_N, elem % block_N], dst_pe=dst_rank)
              }
            };
            T.sync_threads(0, threads);
            T.copy(C_local_high, C_shared);
            T.sync_threads(0, threads);
            if use_tma_epilogue: {
              T.atomic_add(C[local_by * block_M + store_block_M:local_by * block_M + block_M, bx * block_N:(bx + 1) * block_N], C_shared, use_tma=True, tma_wait_complete=True, dst_pe=dst_rank)
            } else: {
              tid = T.get_thread_binding();
              for idx in T.serial(tid, store_block_M * block_N // 2, threads): {
                elem = idx * 2;
                T.atomic_addx2(C[local_by * block_M + store_block_M + elem // block_N, bx * block_N + elem % block_N], C_shared[elem // block_N, elem % block_N], dst_pe=dst_rank)
              }
            };
            T.sync_threads(0, threads)
          }
        }
      }
    };
    return main
  }
}

def ring : Program := tilescale {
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

-- The bare atom_add in the quotation is T.atom_add at T4:70.
open VeriTile.Dist VeriTile.Dist.Primitive VeriTile.TileLang.Scale

example (x : Args) (p : Addr) :
    Mem.lower .tileScale71e7145 .atomAdd "gpu" "release" { x with cells := [p] } =
      some (.lanes [[.access .update p (.atomic .gpu .release)]]) := rfl

example (x : Args) (p : Addr) :
    Mem.lower .tileScale71e7145 .st "gpu" "release" { x with cells := [p] } =
      some (.lanes [[.access .store p (.atomic .gpu .release)]]) := rfl

example (x : Args) :
    Rows.TileScale.«atomic_add».instantiate x = some (.unscopedAtomic x.cells) ∧
    Rows.TileScale.«atomic_addx2».instantiate x = some (.unscopedAtomic x.cells) := ⟨rfl,rfl⟩

end VeriTile.Bench.TileScale.GemmReduceScatter
