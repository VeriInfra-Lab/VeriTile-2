-- Source: tile-ai/tilescale@71e71457d40ed6e6a2dad297936bfdbff21d104b examples/distributed/allgather_gemm/example_allgather_gemm_overlapped.py:1-351
-- Licence: MIT
-- Changes: transcribed to Lean, repaired pull and wait variant, one factory projection without host JIT options
import VeriTile.TileLang

/-! #2582. Source projection of `example_allgather_gemm_overlapped_fixed.py`, `gemm_kernel.main_persistent`.
The AST comparison is in `scripts/check_frontend_references.py`. -/
namespace VeriTile.Bench.References.FixedAGPersistent
open VeriTile.TileLang

def program : Program := tilescale {
  def gemm_kernel(M, N, K, num_local_rank, block_M, block_N, block_K, threads, group_size_m, persistent=False, dtype=T.bfloat16, accum_dtype=T.float32): {
    sm_num = get_num_sms();
    m_blocks = T.ceildiv(M, block_M);
    n_blocks = T.ceildiv(N // num_local_rank, block_N);
    waves = T.ceildiv(m_blocks * n_blocks, sm_num);
    M_per_rank = M // num_local_rank;
    GROUP_SIZE_M = group_size_m;
    @T.prim_func def main_persistent(A: T.Tensor((M, K), dtype), B: T.Tensor((K, N // num_local_rank), dtype), signal_buffer: T.Tensor(num_local_rank, T.uint32), C: T.Tensor((M, N // num_local_rank), dtype)): {
      with T.Kernel(sm_num, threads=threads) as bid: {
        local_rank = T.get_rank();
        A_shared = T.alloc_shared((block_M, block_K), dtype);
        B_shared = T.alloc_shared((block_K, block_N), dtype);
        C_shared = T.alloc_shared((block_M, block_N), dtype);
        C_local = T.alloc_fragment((block_M, block_N), accum_dtype);
        num_pid_m = T.ceildiv(M, block_M);
        num_pid_n = T.ceildiv(N // num_local_rank, block_N);
        total_tiles = num_pid_m * num_pid_n;
        for w in T.serial(waves): {
          tile_id = bid + w * sm_num;
          if tile_id < total_tiles: {
            num_pid_in_group = GROUP_SIZE_M * num_pid_n;
            group_id = tile_id // num_pid_in_group;
            first_pid_m = group_id * GROUP_SIZE_M;
            group_size_m = T.min(num_pid_m - first_pid_m, GROUP_SIZE_M);
            pid_m_ = first_pid_m + tile_id % num_pid_in_group % group_size_m;
            pid_n_ = tile_id % num_pid_in_group // group_size_m;
            m_offset = M_per_rank * local_rank;
            pid_m_offset = T.ceildiv(m_offset, block_M);
            pid_m = (pid_m_ + pid_m_offset) % num_pid_m;
            pid_n = pid_n_;
            T.clear(C_local);
            row_beg = pid_m * block_M;
            row_end = T.min((pid_m + 1) * block_M, M) - 1;
            owner_beg = row_beg // M_per_rank;
            owner_end = row_end // M_per_rank;
            for owner_rank in T.serial(owner_beg, owner_end + 1): {
              if owner_rank != local_rank: {
                T.wait_eq(signal_buffer[owner_rank], 1, scope="sys", semantics="acquire")
              }
            };
            T.sync_threads();
            for k in T.Pipelined(T.ceildiv(K, block_K), num_stages=3): {
              T.copy(A[pid_m * block_M, k * block_K], A_shared);
              T.copy(B[k * block_K, pid_n * block_N], B_shared);
              T.gemm(A_shared, B_shared, C_local)
            };
            T.copy(C_local, C_shared);
            T.copy(C_shared, C[pid_m * block_M, pid_n * block_N])
          }
        }
      }
    };
    return main_persistent
  }
}

end VeriTile.Bench.References.FixedAGPersistent
